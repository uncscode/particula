"""Trial calculations for warm parcels at fixed dry density."""

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from particula.dynamics import parcel
from particula.dynamics._forced_parcel import _WaterParcel
from particula.dynamics._parcel_forcing import (
    IntervalControls,
    IntervalForcing,
    ParcelBatch,
    background,
)
from particula.dynamics.parcel import (
    LATENT,
    RHO_W,
    RV,
    SIGMA,
    WATER_FACTOR,
    FloatArray,
)
from particula.execution.ode import TrialDomainError, _rk23_stages


@dataclass(frozen=True)
class WaterParcel(_WaterParcel):
    """Bind a water process to native lanes and a carrier gas.

    Supply dimensionless kappa, dry material density in kg/m³, distinct
    dry_lane and liquid_lane, full ordered gas_names and the index
    vapor_lane of partitioning 'water'. Carrier gas constants rd, rv and
    dry heat capacity cp use J/(kg K) on their respective mass bases.
    The carrier uses constant-pressure cp for latent temperature feedback
    even at fixed dry density. The particle law retains its own water
    vapor constant.
    """

    cp: float

    def __post_init__(self) -> None:
        """Require a physical carrier heat capacity."""
        super().__post_init__()
        if (
            isinstance(self.cp, (bool, np.bool_))
            or not isinstance(self.cp, (float, int, np.floating))
            or not 0 < float(self.cp) < math.inf
        ):
            raise ValueError("cp must be finite and positive")
        object.__setattr__(self, "cp", float(self.cp))


@dataclass(frozen=True)
class _Classes:
    """Occupied classes in box order then increasing class ID."""

    box: NDArray[np.intp]
    slot: NDArray[np.intp]
    ids: NDArray[np.int64]
    counts: FloatArray
    initial: FloatArray
    dry_r3: FloatArray
    dry: FloatArray
    groups: tuple[slice, ...]

    @classmethod
    def pack(cls, batch: ParcelBatch, process: WaterParcel):
        """Select occupied slots without touching padding."""
        p = batch.state.particles
        box, slot = np.nonzero(batch.occupied)
        order = np.lexsort((batch.class_id[box, slot], box))
        box, slot = box[order], slot[order]
        ends = np.searchsorted(box, np.arange(p.n_boxes + 1))
        groups = tuple(
            slice(i, j) for i, j in zip(ends[:-1], ends[1:], strict=True)
        )
        dry_r3 = p.masses[box, slot, process.dry_lane] / (
            4 * np.pi / 3 * process.dry_density
        )
        return cls(
            box,
            slot,
            batch.class_id[box, slot],
            p.population[box, slot],
            p.masses[box, slot, process.liquid_lane],
            dry_r3,
            np.cbrt(dry_r3),
            groups,
        )

    def totals(self, values: FloatArray) -> FloatArray:
        """Reduce extensive values in stable class order with compensation."""
        return np.array([math.fsum(values[group]) for group in self.groups])


@dataclass(frozen=True)
class TrialState:
    """Provisional air per box in K, kg/kg dry, Pa and saturation ratio.

    Water is kg per particle and radii are m in packed class order.
    """

    time_s: float
    temperature: FloatArray
    q: FloatArray
    pressure: FloatArray
    rh: FloatArray
    water_kg: FloatArray
    wet_radius: FloatArray


@dataclass(frozen=True)
class Evaluation:
    """Raw growth with donor checks relative to the accepted step start.

    delta_kg is signed per class. gross_kg and release_kg are nonnegative
    magnitudes per box. Saturation pressure is Pa per box. Growth factors
    and water_rate (kg/s per particle) use packed class order.
    liquid_mixing_rate is the sum in kg/(kg dry s) per box.
    """

    state: TrialState
    delta_kg: FloatArray
    gross_kg: FloatArray
    release_kg: FloatArray
    background_change_kg: FloatArray
    remaining_kg: FloatArray
    saturation: FloatArray
    growth: parcel._WaterGrowth
    water_rate: FloatArray
    liquid_mixing_rate: FloatArray


def _state(classes, process, forcing, segment, time, water) -> TrialState:
    """Apply cumulative phase feedback to prescribed air at one clock."""
    if np.any(water < 0) or not np.isfinite(water).all():
        raise TrialDomainError("invalid per-particle water inventory")
    water_r3 = water / WATER_FACTOR
    radius = np.cbrt(classes.dry_r3 + water_r3)
    if (
        np.any(radius > 30e-6)
        or np.any(radius < classes.dry)
        or np.any((water > 0) & (water_r3 == 0))
    ):
        raise TrialDomainError("unsupported wet radius or unresolved film")
    liquid = classes.totals(classes.counts * (water - classes.initial))
    t0, q0 = background(forcing, segment, time)
    q = q0 - liquid / forcing.dry_mass
    temp = t0 + LATENT * liquid / (forcing.dry_mass * process.cp)
    return _air(process, forcing, time, water, radius, temp, q)


def _air(process, forcing, time, water, radius, temp, q) -> TrialState:
    """Close the carrier EOS for a trial stage or published boundary."""
    if np.any(q < 0) or np.any((temp < 273.15) | (temp > 308.15)):
        raise TrialDomainError("invalid vapor or temperature after exchange")
    density = forcing.density[0]
    pressure = density * (process.rd + process.rv * q) * temp
    rh = density * process.rv * q * temp / parcel._saturation_pressure(temp)
    if not np.isfinite((temp, q, pressure, rh)).all() or np.any(pressure <= 0):
        raise TrialDomainError("nonphysical air state")
    return TrialState(time, temp, q, pressure, rh, water, radius)


def _relaxed(
    evaluation: Evaluation, classes: _Classes, process: WaterParcel, h: float
) -> FloatArray:
    """Match the restoring slope in gpu.kernels.parcel._grown_radius.

    Factor the difference of squares to obtain Δr, then update shell mass.
    This preserves a carried film when the increment is zero.
    """
    state, growth = evaluation.state, evaluation.growth
    r = state.wet_radius
    solute = process.kappa * classes.dry**3
    denominator = state.water_kg / WATER_FACTOR + solute
    length = 2 * SIGMA / (RV * RHO_W * state.temperature[classes.box])
    derivative = growth.kelvin * (
        3 * r**2 * solute / denominator**2 - growth.activity * length / r**2
    )
    relaxation = np.maximum(derivative / (r * growth.resistance), 0.0)
    delta = h * growth.dr2 / (1 + h * relaxation)
    squared = r**2 + delta
    if np.any(squared <= 0):
        raise TrialDomainError("nonpositive trial squared radius")
    new = np.sqrt(squared)
    dr = delta / (new + r)
    return state.water_kg + WATER_FACTOR * dr * (new**2 + new * r + r**2)


@dataclass
class _Step:
    """Shared accepted boundary for all stages and retries of one step."""

    classes: _Classes
    process: WaterParcel
    forcing: IntervalForcing
    controls: IntervalControls
    segment: int
    start: TrialState
    device: ClassVar[str] = "cpu"
    launches: int = 0

    def check_donors(self, water):
        """Require remaining donors in kg and in the carrier mixing ratio."""
        if np.any(water < 0) or not np.isfinite(water).all():
            raise TrialDomainError("invalid per-particle water inventory")
        c = self.classes
        delta = c.counts * (water - self.start.water_kg)
        gross = c.totals(np.maximum(delta, 0))
        mass = self.forcing.dry_mass
        available = mass * self.start.q
        if np.any(gross > available):
            raise TrialDomainError("gross demand exceeds starting vapor")
        # Dividing by dry mass can consume the last spacing of vapor
        # even when the extensive comparison leaves a positive remainder.
        depleted = (gross == available) | (gross / mass >= self.start.q)
        if np.any((gross > 0) & depleted) or np.any(
            (self.start.water_kg > 0) & (water == 0)
        ):
            raise TrialDomainError("unresolved donor depletion")
        return delta, gross

    def propose(self, time, water):
        """Reject excess gross condensation before crediting evaporation."""
        delta, gross = self.check_donors(water)
        state = _state(
            self.classes, self.process, self.forcing, self.segment, time, water
        )
        # A falling blank or rounding the cumulative gain can consume
        # vapor even if the local demand passed the start-of-step guard.
        if np.any((gross > 0) & (state.q == 0)):
            raise TrialDomainError("unresolved donor depletion")
        return state, delta, gross

    def evaluate(self, time, water):
        """Evaluate all occupied classes against the same provisional air."""
        state, delta, gross = self.propose(time, water)
        c = self.classes
        b = c.box
        es = parcel._saturation_pressure(state.temperature)
        growth = parcel._water_growth(
            state.wet_radius,
            c.dry,
            self.process.kappa,
            state.temperature[b],
            state.pressure[b],
            state.rh[b],
            es[b],
            water_r3=water / WATER_FACTOR,
        )
        rate = 2 * np.pi * RHO_W * state.wet_radius * growth.dr2
        return self.record(state, delta, gross, es, growth, rate)

    def record(self, state, delta, gross, es, growth, rate):
        """Check the actual rate used by either backend before reduction."""
        c = self.classes
        if (
            not np.isfinite(rate).all()
            or not np.all(np.asarray(growth.resistance) > 0)
            or not np.isfinite(growth.resistance).all()
        ):
            raise TrialDomainError("invalid growth rate or resistance")
        mixing_rate = c.totals(c.counts * rate) / self.forcing.dry_mass
        if not np.isfinite(mixing_rate).all():
            raise TrialDomainError("invalid aggregate liquid mixing rate")
        _, before = background(self.forcing, self.segment, self.start.time_s)
        _, now = background(self.forcing, self.segment, state.time_s)
        return Evaluation(
            state,
            delta,
            gross,
            c.totals(np.maximum(-delta, 0)),
            (now - before) * self.forcing.dry_mass,
            state.q * self.forcing.dry_mass,
            es,
            growth,
            rate,
            mixing_rate,
        )

    def error(self, end, defect):
        """Control the same water defect in particle, vapor and heat units."""
        dq = (
            self.classes.totals(self.classes.counts * defect)
            / self.forcing.dry_mass
        )
        dt = dq * LATENT / self.process.cp
        controls = self.controls

        def scaled(error, before, after, atol):
            scale = atol + controls.rtol * np.maximum(
                np.abs(before), np.abs(after)
            )
            return float(np.max(np.abs(error) / scale))

        return max(
            scaled(
                defect, self.start.water_kg, end.water_kg, controls.atol_water
            ),
            scaled(dq, self.start.q, end.q, controls.atol_q),
            scaled(
                dt,
                self.start.temperature,
                end.temperature,
                controls.atol_temperature,
            ),
        )

    def trial(self, h, end, evaluations):
        """Attempt a synchronized batch with no writes to accepted data."""
        water = self.start.water_kg
        if not self.controls.phase_exchange or not water.size:
            return self.propose(end, water)[0], 0.0

        return self.advance(h, end, evaluations)

    def advance(self, h, end, evaluations):
        """Advance the populated batch with NumPy and the native RK stages."""
        water = self.start.water_kg

        def rate(t, y):
            probe = self.evaluate(t, y)
            evaluations.append(probe)
            return probe.water_rate

        first = rate(self.start.time_s, water)
        if self.controls.method == "fixed_relaxed":
            candidate = _relaxed(evaluations[0], self.classes, self.process, h)
            return self.propose(end, candidate)[0], 0.0
        _, defect, _ = _rk23_stages(
            rate, self.start.time_s, water, h, end, first
        )
        final = evaluations[-1].state
        return final, self.error(final, defect)
