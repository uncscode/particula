"""Observe product formation at a volume-equivalent diameter threshold."""

from dataclasses import dataclass
from numbers import Real

import numpy as np
from numpy.typing import NDArray

from particula.runnable import RunnableABC


@dataclass(frozen=True)
class DiameterCrossings(RunnableABC):
    """Count upward crossings by condensation and by applied binary mergers.

    Compose with fixed-step prepared Warp CPU processes. Active resolved slots
    must each represent one particle. Condensation must preserve or increase
    each particle's material volume at every substep. Wall loss may remove a
    product after it has crossed. Initial particles contribute zero events.

    Args:
        target_diameter: Positive volume-equivalent spherical diameter [m].
            Equality after an update counts when all parents began below it.
    """

    target_diameter: float = 5e-9

    def _validate_batch(self, aerosol):
        particles = aerosol.particles
        if particles.distribution_type != "particle_resolved" or np.any(
            (particles.population != 0) & (particles.population != 1)
        ):
            raise ValueError("crossings require unit active resolved counts")
        d = self.target_diameter
        if isinstance(d, bool) or not isinstance(d, Real):
            raise ValueError("target diameter must be a finite positive number")
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            volume = np.pi / 6 * np.float64(d) ** 3
        if not np.isfinite(volume) or volume <= 0:
            raise ValueError("target diameter requires a representable volume")

    def execute(self, *args, **kwargs):
        """Use prepared execution to observe accepted physical updates."""
        raise NotImplementedError("DiameterCrossings requires prepared Warp")


@dataclass(frozen=True)
class CrossingInterval:
    """Per-box counts and rates for growth (column 0) and merger (column 1).

    Counts and rates have shape (boxes, 2). Per-box and pooled rates use
    m⁻³ s⁻¹. Each pooled channel uses the combined volume-time exposure.
    """

    counts: NDArray[np.int64]
    rates: NDArray[np.float64]
    pooled_rates: NDArray[np.float64]


@dataclass(frozen=True)
class CrossingObservation:
    """Detached cumulative counts at a completed prepared-runner boundary.

    Attributes:
        time: Absolute simulation time [s].
        box_ids: Stable logical identifiers in box order.
        volumes: Represented air volume in each box [m³].
        counts: Integer product counts (boxes, 2), growth then merger.
        run_id: Opaque identity preserved by exact checkpoint continuation.
    """

    time: float
    box_ids: tuple[str, ...]
    volumes: NDArray[np.float64]
    counts: NDArray[np.int64]
    run_id: bytes

    def interval_since(self, start: "CrossingObservation") -> CrossingInterval:
        """Calculate interval counts and rates from two cumulative readings.

        Args:
            start: Earlier observation on the same trajectory, including one
                retained before restarting that trajectory from a checkpoint.

        Raises:
            ValueError: Time does not increase, box exposures or run identity
                differ, or a cumulative count decreases.
        """
        if self.run_id != start.run_id or self.box_ids != start.box_ids:
            raise ValueError(
                "crossing observations belong to different runs or boxes"
            )
        if not np.array_equal(self.volumes, start.volumes):
            raise ValueError("crossing observations require fixed box volumes")
        duration = self.time - start.time
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("crossing interval requires positive elapsed time")
        if np.any(self.counts < start.counts):
            raise ValueError("cumulative crossing counts decreased")
        counts = self.counts - start.counts
        exposure = self.volumes * duration
        return CrossingInterval(
            counts,
            counts / exposure[:, None],
            counts.sum(axis=0, dtype=np.float64) / exposure.sum(),
        )
