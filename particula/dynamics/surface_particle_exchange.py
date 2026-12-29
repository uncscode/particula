"""Deposition and resuspension in fixed size bins (Theory §5.4.3).

With the primary source off, Equation 5.4.3.1 acts on whole-box counts
x = V N in air and y = A B on the surface. Deposition k and return r
exchange grains, while clean-air ventilation removes only airborne grains.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from particula.runnable import RunnableABC


def _values(name: str, value: ArrayLike) -> NDArray[np.float64]:
    """Own finite, nonnegative real inputs without discarding a mask."""
    if np.ma.is_masked(value) or np.asarray(value).dtype.kind not in "iuf":
        raise ValueError(f"{name} must be real and unmasked")
    result = np.array(value, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(result)) or np.any(result < 0):
        raise ValueError(f"{name} must be finite and nonnegative")
    return result


def _advance(air, surface, deposition, lift, ventilation, dt):
    """Apply the exact two-state exponential to each bin's pair of counts."""
    # M = [[-loss, lift], [deposition, -lift]]. The positive decay rates
    # have product ventilation * lift. Use it to avoid subtracting nearly
    # equal roots when exchange is much faster than net removal.
    loss = deposition + ventilation
    difference = loss - lift
    coupling = np.sqrt(deposition) * np.sqrt(lift)
    gap = np.hypot(difference, 2 * coupling)
    larger = (gap + np.abs(difference)) / 2
    fast = np.minimum(loss, lift) + larger
    slow = np.minimum(ventilation, lift) * np.divide(
        np.maximum(ventilation, lift),
        fast,
        out=np.zeros_like(fast),
        where=fast > 0,
    )

    # exp(M t) = exp(-fast t) I + factor * (M + fast I).
    # The smaller diagonal of M + fast I follows from its zero determinant.
    smaller = coupling * np.divide(
        coupling, larger, out=np.zeros_like(larger), where=larger > 0
    )
    air_diagonal = np.where(difference > 0, smaller, larger)
    surface_diagonal = np.where(difference > 0, larger, smaller)
    decay = np.exp(-fast * dt)
    # At a repeated root the divided difference tends to t exp(-slow t).
    factor = np.exp(-slow * dt) * np.divide(
        -np.expm1(-gap * dt), gap, out=np.full_like(gap, dt), where=gap > 0
    )
    return (
        (decay + factor * air_diagonal) * air + (factor * lift) * surface,
        (decay + factor * surface_diagonal) * surface
        + (factor * deposition) * air,
    )


class SurfaceParticleExchange(RunnableABC):
    """Exchange discrete particles with a surface in a well-mixed CPU box.

    Use one instance per simulation. The initial deposit has the same
    per-grain material masses and charge as the corresponding airborne
    bin. The first positive step fixes these properties and material
    densities for subsequent calls. Only airborne counts and the process's
    surface stock change. No primary source or gas dilution is applied.

    Args:
        surface_area: Positive area in m², the same for each box.
        initial_stock: Grains per m², shape (boxes, bins) or (bins,) for
            one box. Each row represents a separate surface.
        deposition_rate: First-order coefficients in s⁻¹, shape (bins,).
            For settling at speed w use w times area divided by air volume.
        return_rate: Fractional rates of return in s⁻¹, shape (bins,).
        ventilation_rate: Clean-air removal rate in s⁻¹, shared by all
            boxes and bins. Zero gives closed exchange.

    All inputs must be finite and nonnegative. Rate vectors are shared
    across boxes. Inherited ``rate`` reports the net airborne tendency in
    grains m⁻³ s⁻¹ with shape (boxes, bins). Read ``surface_stock`` after
    each ``execute`` call. Each substep commits both stocks together.
    """

    def __init__(
        self,
        *,
        surface_area: float,
        initial_stock: ArrayLike,
        deposition_rate: ArrayLike,
        return_rate: ArrayLike,
        ventilation_rate: float = 0.0,
    ) -> None:
        """Copy the initial stock and constant exchange coefficients."""
        area = _values("surface_area", surface_area)
        ventilation = _values("ventilation_rate", ventilation_rate)
        if area.ndim or area <= 0:
            raise ValueError("surface_area must be a positive scalar")
        if ventilation.ndim:
            raise ValueError("ventilation_rate must be scalar")
        self._area = float(area)
        self._ventilation = float(ventilation)
        stock = _values("initial_stock", initial_stock)
        if stock.ndim not in (1, 2) or not stock.size:
            raise ValueError("initial_stock requires nonempty discrete bins")
        self._stock = np.atleast_2d(stock)
        self._deposition = _values("deposition_rate", deposition_rate)
        self._lift = _values("return_rate", return_rate)
        shape = (self._stock.shape[1],)
        if self._deposition.shape != shape or self._lift.shape != shape:
            raise ValueError("supply one deposition and return rate per bin")
        self._bins: tuple | None = None

    @property
    def surface_stock(self) -> NDArray[np.float64]:
        """Return a detached (boxes, bins) array in grains per m²."""
        return self._stock.copy()

    def _writer_fields(self, aerosol):
        return ("particles.population",)

    def _validate_batch(self, aerosol):
        particles = aerosol.particles
        if particles.distribution_type != "discrete":
            raise ValueError("surface exchange requires discrete bins")
        if particles.population.shape != self._stock.shape:
            raise ValueError("surface stock must match particle boxes and bins")
        if np.any(~np.any(particles.masses > 0, axis=-1)):
            raise ValueError("every bin requires positive grain mass")
        if self._bins is not None and not all(
            np.array_equal(old, current)
            for old, current in zip(
                self._bins, _properties(particles), strict=True
            )
        ):
            raise ValueError("surface exchange requires fixed bin properties")

    def _box_worker(self, box, boxes, transaction):
        worker = super()._box_worker(box, boxes, transaction)
        worker._stock = self._stock[box : box + 1]
        return worker

    def _rate_box(self, aerosol):
        particles = aerosol.particles
        with np.errstate(over="raise", invalid="raise"):
            returned = self._lift * (self._stock[0] * self._area)
            removed = (
                self._deposition + self._ventilation
            ) * particles.population[0]
            return (returned - removed) / particles.volume[0]

    def _execute_box(self, aerosol, time_step, sub_steps=1):
        if time_step == 0:
            return aerosol
        particles = aerosol.particles
        with np.errstate(over="raise", invalid="raise"):
            air, surface = _advance(
                particles.population,
                self._stock * self._area,
                self._deposition,
                self._lift,
                self._ventilation,
                time_step,
            )
            particles.population[:] = air
            # An isolated surface must survive even a non-exact round
            # trip between areal stock and whole-box counts.
            isolated = (self._deposition == 0) & (self._lift == 0)
            self._stock = np.where(isolated, self._stock, surface / self._area)
        if self._bins is None:
            self._bins = _properties(particles)
        return aerosol

    def _prepare_commit(self, workers, uses_context):
        stock = np.concatenate([worker._stock for worker in workers])
        bins = self._bins
        if bins is None:
            masses, charge, density = zip(
                *(worker._bins for worker in workers), strict=True
            )
            bins = (np.concatenate(masses), np.concatenate(charge), density[0])

        def commit():
            self._stock = stock
            self._bins = bins

        return commit


def _properties(particles):
    """Identify the fixed grain in every bin on the staged CPU state."""
    return particles.masses, particles.charge, particles.density
