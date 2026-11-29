"""Couple two-dimensional cloud mass streamfunctions to aerosol transport."""

from dataclasses import dataclass, field

import numpy as np

from particula.abc_builder import BuilderABC
from particula.coupling.flows import (
    DirectionalMixing,
    GridInterval,
    SpatialFlow,
)
from particula.flow.kinematic.stratocumulus import StratocumulusEddy


def streamfunction_transfers(grid, psi, seconds):
    """Integrate outward face transfers from corner mass flux (kg/m/s).

    Args:
        grid: Cartesian grid with uniform slice thickness in metres.
        psi: Mass streamfunction at x and z edges, shape (nx+1, nz+1).
        seconds: Duration in seconds, or one for a time-integrated field.

    Returns:
        Six signed transfers per cell in kg dry air, ordered west to top.
    """
    nx, ny, nz = grid.shape
    scale = seconds * grid.spacing[1]
    east = -np.diff(psi, axis=1) * scale
    upward = np.diff(psi, axis=0) * scale
    q = np.zeros((nx, ny, nz, 6))
    q[..., 0] = -east[:-1, None, :]
    q[..., 1] = east[1:, None, :]
    q[..., 4] = -upward[:, None, :-1]
    q[..., 5] = upward[:, None, 1:]
    return q.reshape(-1, 6)


@dataclass(frozen=True)
class StratocumulusFlow(SpatialFlow):
    """Combine the published wind and sounding for parcel and grid forcing."""

    eddy: StratocumulusEddy = field(default_factory=StratocumulusEddy)

    def sample(self, xyz, time, *, device="cpu"):
        """Return wind, T, p and dry-air vapor ratio at world coordinates."""
        wind = self.eddy.velocity(xyz, time, device=device)
        z = np.asarray(xyz)[:, 2]
        return np.column_stack((wind, *self.eddy.profile.sample(z)))

    def interval(self, grid, start, end, mixing=None, *, device="cpu"):
        """Integrate dry-air transfers on the full periodic eddy domain."""
        if not np.isfinite([start, end]).all() or end <= start:
            raise ValueError("require increasing finite seconds")
        if (
            grid.bed
            or grid.bounds[0] != (0, self.eddy.width)
            or grid.bounds[2] != (0, self.eddy.depth)
            or grid.boundaries[:2] != ("periodic", "periodic")
        ):
            raise ValueError("require flat periodic grid spanning the eddy")
        if mixing is None:
            mixing = DirectionalMixing()
        if not isinstance(mixing, DirectionalMixing):
            raise ValueError(
                "the eddy supports constant directional diffusivity"
            )
        x, _, z = grid.edges
        psi = self.eddy.streamfunction(x[:, None], z[None, :])
        psi[-1] = psi[0]
        transfer = streamfunction_transfers(grid, psi, end - start)
        dx, dy, _ = grid.spacing
        mass = self.eddy.profile.column_mass(z[:-1], z[1:]) * dx * dy
        mass = np.broadcast_to(mass, grid.shape).ravel()
        air = self.sample(grid.centers, start, device=device)
        exchange = np.zeros_like(transfer)
        for side in range(6):
            axis = side // 2
            coefficient = mixing.diffusivity[axis]
            if coefficient and grid.shape[axis] > 1:
                points, area = grid.face_geometry(side)
                # Horizontal faces sample density at the interface. Vertical
                # faces integrate density over exactly the same cell layer.
                density = (
                    self.eddy.profile.density(points[:, 2])
                    if axis == 2
                    else mass / grid.volume
                )
                exchange[:, side] = (
                    (end - start)
                    * coefficient
                    * density
                    * (np.abs(area[:, axis]) / grid.spacing[axis])
                )
                exchange[grid.neighbors[:, side] < 0, side] = 0.0
        for side in (1, 3, 5):
            neighbors = grid.neighbors[:, side]
            active = neighbors >= 0
            exchange[neighbors[active], side - 1] = exchange[active, side]
        return GridInterval(
            start,
            end,
            air,
            transfer,
            exchange,
            air[:, :3],
            np.broadcast_to(mixing.diffusivity, (len(mass), 3)),
            mass,
        )


class StratocumulusBuilder(BuilderABC):
    """Build the fixed 2015 published stratocumulus benchmark."""

    def build(self):
        """Return its spatial and parcel forcing adapter."""
        return StratocumulusFlow()
