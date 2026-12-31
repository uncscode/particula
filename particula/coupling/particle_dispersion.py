"""Resolved particle transport using prescribed eddy diffusivity."""

import hashlib
from dataclasses import dataclass
from inspect import getattr_static
from typing import ClassVar

import numpy as np

from particula._citation_guard import native_real, seen_marks


def _particle_duration(frame):
    """Subtract accepted times at their precision or higher, in seconds."""
    start, end = frame.start, frame.end
    if isinstance(start, (int, np.integer)) and isinstance(
        end, (int, np.integer)
    ):
        return float(int(end) - int(start))
    # Rounding a large absolute time first can erase or lengthen a short
    # flight. Promote narrow inputs, then round only the duration for Warp.
    dtype = np.result_type(start, end, np.float64)
    with np.errstate(over="ignore"):
        return float(np.subtract(end, start, dtype=dtype))


def _forward_interval(start, end):
    """Check the duration in the supplied arithmetic without changing it."""
    if not all(native_real(t) and np.ndim(t) == 0 for t in (start, end)):
        return False
    try:
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            duration = end - start
            # NumPy cannot check Python integers wider than uint64 directly.
            if type(duration) is int:
                duration = float(duration)
            return end > start and np.isfinite(duration) and duration > 0
    except (TypeError, OverflowError, ValueError):
        return False


def _eligible_walk(owner, frame):
    """Require forward time and the native rule for selecting the walk."""
    return _forward_interval(
        getattr_static(frame, "start", None),
        getattr_static(frame, "end", None),
    ) and (
        getattr_static(frame, "dry_air_mass", None) is not None
        or getattr_static(owner, "_uniform_cartesian")
        is getattr_static(ParticleDispersion, "_uniform_cartesian")
    )


def _coefficients(owner, frame, k, jumps=None):
    """Observe nonzero walk coefficients before any device transfer."""
    if seen_marks() is not None and _eligible_walk(owner, frame):
        from particula.citations._collection import mark

        values = k if jumps is None else jumps
        if (
            type(values) is np.ndarray
            and values.dtype.kind in "fiu"
            and np.isfinite(values).all()
            and np.all(values >= 0)
            and np.any(values)
        ):
            mark(
                "coupling.walk.cartesian"
                if jumps is None
                else "coupling.walk.faces"
            )
    return k, jumps


@dataclass(frozen=True)
class ParticleDispersion:
    """Configure seeded particle dispersion on the accepted forcing sequence.

    Args:
        seed: Unsigned 64-bit integer selecting an independent ensemble.
        max_step: Maximum particle substep in seconds. Decrease this when
            resolving first contact with an open or depositing boundary.
    """

    seed: int
    max_step: float
    algorithm: ClassVar[str] = "prescribed-dispersion-v1"

    def __post_init__(self):
        """Validate the seed and duration before allocating particle arrays."""
        if type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ValueError(
                "supply an unsigned 64-bit particle dispersion seed"
            )
        if not np.isfinite(self.max_step) or self.max_step <= 0:
            raise ValueError("particle dispersion max_step must be positive")

    def configuration(self):
        """Return the restart contract for counter-based particle draws."""
        return dict(
            algorithm=self.algorithm, seed=self.seed, max_step=self.max_step
        )

    def keys(self, particle_ids):
        """Derive one stable key per identity, independent of storage order."""
        seed = self.seed.to_bytes(8, "little")
        return np.fromiter(
            (
                int.from_bytes(
                    hashlib.blake2b(
                        name.encode("utf-8"), digest_size=8, key=seed
                    ).digest(),
                    "little",
                )
                for name in particle_ids
            ),
            dtype=np.uint64,
        )

    def coefficients(self, grid, frame):
        """Return constant Cartesian K or full-interval jump fractions.

        Each shared face moves an equal fraction of the same physical volume
        in either direction. An absorbing exterior uses the distance from
        the cell center to the face; reflecting faces transfer zero mass.

        Inside `citations.collect()`, nonzero coefficients identify the
        selected walk. A grid run can calculate these before any particle
        launches, so this observation alone cannot establish a random draw.
        """
        active = np.asarray(grid.shape) > 1
        k = frame.diffusivity * active
        if frame.dry_air_mass is not None:
            # The Eulerian exchange diffuses a mixing ratio. An independent
            # spatial random walk uses K in m²/s directly.
            if grid.bed or not np.all(k == k[0]):
                raise ValueError(
                    "dry-mass particle walks require flat grid and constant K"
                )
            return _coefficients(self, frame, k[0])
        if self._uniform_cartesian(grid, frame, k, active):
            return _coefficients(self, frame, k[0])
        dt = _particle_duration(frame)
        exchange = frame.mixing.copy()
        for side, mode in enumerate(grid.boundaries):
            axis = side // 2
            if not active[axis]:
                exchange[:, side] = 0
            elif mode in ("deposit", "open"):
                ref, area = grid.face_geometry(side)
                width = grid.spacing[axis]
                if axis == 2:
                    width = width * grid.jacobian(ref[:, 0])
                exterior = grid.neighbors[:, side] < 0
                conductance = 2 * k[:, axis] * abs(area[:, axis]) / width
                exchange[exterior, side] = dt * conductance[exterior]
        return _coefficients(
            self, frame, np.zeros(3), exchange / grid.volume[:, None]
        )

    @staticmethod
    def _uniform_cartesian(grid, frame, k, active):
        """Check both cell samples and face conductances against constant K."""
        if grid.bed or not np.all(k == k[0]):
            return False
        dt = _particle_duration(frame)
        for axis in np.flatnonzero(active):
            side = 2 * axis + 1
            internal = grid.neighbors[:, side] >= 0
            # A low exterior has no inward neighbor. Its interior counterpart
            # is covered by the positive face of the adjacent cell.
            expected = (
                dt
                * k[0, axis]
                * grid.volume[internal]
                / grid.spacing[axis] ** 2
            )
            if not np.allclose(
                frame.mixing[internal, side],
                expected,
                rtol=16 * np.finfo(float).eps,
                atol=0,
            ):
                return False
        return True
