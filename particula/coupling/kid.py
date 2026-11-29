"""Parcel and conservative-grid adapters for prescribed KiD-A fields."""

from dataclasses import dataclass

import numpy as np

from particula.abc_builder import BuilderABC
from particula.coupling.flows import (
    DirectionalMixing,
    GridInterval,
    SpatialFlow,
)
from particula.coupling.kinematic import streamfunction_transfers
from particula.flow.kinematic.kid import (
    HawaiianCumulus,
    KidField,
    KidStratocumulus,
)


@dataclass(frozen=True)
class KidFlow(SpatialFlow):
    """Pair a spatial KiD-A wind with its original initialized atmosphere.

    Use a periodic section for warm stratocumulus, and open east and west
    faces for the Hawaiian shower and storm-relative squall line. All cases
    have impermeable air at the lid and floor, with optional particle
    deposition at the floor. The host orchestrates parcel and grid forcing.
    """

    field: KidField

    def sample(self, xyz, time, *, device="cpu"):
        """Return u, v, w (m/s), T (K), p (Pa), vapor (kg/kg dry air)."""
        wind = self.field.velocity(xyz, time, device=device)
        return np.column_stack(
            (wind, *self.field.profile.sample(np.asarray(xyz)[:, 2]))
        )

    def _transfers(self, grid, time):
        x, _, z = grid.edges
        psi = self.field.streamfunction(x[:, None], z[None, :], time)
        if self.field.periodic:
            psi[-1] = psi[0]
        return streamfunction_transfers(grid, psi, 1.0)

    def interval(self, grid, start, end, mixing=None, *, device="cpu"):
        """Integrate kg of reference air, stopping at knots and sign changes.

        Between source knots each face rate is linear in time. A reversal
        changes the donor and therefore starts a new accepted interval.
        """
        self.field._check_time(start)
        self.field._check_time(end)
        if end <= start:
            raise ValueError("require increasing KiD interval times")
        side = "periodic" if self.field.periodic else "open"
        if (
            grid.bed
            or grid.bounds[0] != (0, self.field.width)
            or grid.bounds[2] != (0, self.field.depth)
            or grid.boundaries[:2] != (side, side)
            or grid.boundaries[4] not in ("closed", "deposit")
            or grid.boundaries[5] != "closed"
        ):
            raise ValueError(
                "grid must span the KiD domain and match its boundaries"
            )
        if mixing is not None and (
            not isinstance(mixing, DirectionalMixing) or any(mixing.diffusivity)
        ):
            raise ValueError("the reference flow uses zero unresolved mixing")
        stop = min(end, next(k for k in self.field.knots if k > start))
        first = self._transfers(grid, start)
        last = self._transfers(grid, stop)
        reverse = ((first > 0) & (last < 0)) | ((first < 0) & (last > 0))
        if np.any(reverse):
            fraction = first[reverse] / (first[reverse] - last[reverse])
            cross = start + (stop - start) * fraction
            # A computed root can coincide with the previous accepted time
            # within a few ulps. Ignore only roots indistinguishable from
            # this boundary to avoid repeated zero-duration advances.
            future = cross[
                cross > start + 16 * np.spacing(max(1.0, abs(start)))
            ]
            if len(future):
                stop = float(future.min())
                last = self._transfers(grid, stop)
        dt = stop - start
        transfer = 0.5 * dt * (first + last)
        air = self.sample(grid.centers, start + dt / 2, device=device)
        z = grid.edges[2]
        mass = self.field.profile.column_mass(z[:-1], z[1:]) * np.prod(
            grid.spacing[:2]
        )
        return GridInterval(
            start,
            stop,
            air,
            transfer,
            np.zeros_like(transfer),
            air[:, :3],
            np.zeros_like(air[:, :3]),
            np.broadcast_to(mass, grid.shape).ravel(),
        )


class KidBuilder(BuilderABC):
    """Construct a KiD spatial provider, optionally setting the Sc peak wind."""

    def __init__(self, case):
        """Select a spatial case by name."""
        super().__init__(["peak_speed"] if case == "stratocumulus" else [])
        self.case = case
        self.peak_speed = 0.25

    def set_peak_speed(self, value, units="m/s"):
        """Set nominal vertical wind (m/s) for the weak or strong Sc case."""
        from particula.util.convert_units import get_unit_conversion

        self.peak_speed = float(
            value
            if units == "m/s"
            else get_unit_conversion(units, "m/s", value=value)
        )
        return self

    def build(self):
        """Return the fixed-domain, named spatial case adapter."""
        if self.case == "stratocumulus":
            return KidFlow(KidStratocumulus(self.peak_speed))
        if self.case == "cumulus":
            return KidFlow(HawaiianCumulus())
        if self.case == "squall":
            from particula.flow.kinematic.kid_squall import KidSquallLine

            return KidFlow(KidSquallLine())
        raise ValueError("unknown spatial KiD case")
