"""Π Chamber vertical section, with signed native face fluxes in m³/s."""

from dataclasses import dataclass

import numpy as np
from particula.coupling import FlowGrid
from particula.coupling.flow_replay import GridReplay
from particula.coupling.flows import GridInterval
from particula.coupling.kinematic import streamfunction_transfers


@dataclass(frozen=True)
class ChamberFlow:
    """Mean flow in a 2 m × 1 m slice with equivalent cylindrical volume π m³.

    modes=1 gives one roll, modes=2 gives opposing rolls. speed is the
    signed peak vertical roll velocity in m/s before adding the inlet.
    inlet_width is the effective slit width in m. penetration (m) is the
    e-folding length of the throughflow streamfunction. Neither is measured.
    """

    modes: int = 1
    speed: float = 0.0
    penetration: float = 0.1
    inlet_width: float = 0.16
    inflow: float = 20e-3 / 60

    def __post_init__(self):
        """Reject overlapping inlet/outlet zones and invalid SI inputs."""
        if (
            self.modes not in (1, 2)
            or not np.isfinite(
                [self.speed, self.penetration, self.inlet_width, self.inflow]
            ).all()
            or self.penetration <= 0
            or not 0 < self.inlet_width <= 1.6
            or self.inflow < 0
        ):
            raise ValueError("invalid chamber modes, speed, length or inflow")

    def streamfunction(self, x, z):
        """Volume streamfunction in m²/s. x spans [−1, 1], z spans [0, 1]."""
        x, z = np.asarray(x), np.asarray(z)
        wave = self.modes * np.pi / 2
        roll = self.speed / wave * np.sin(wave * (x + 1)) * np.sin(np.pi * z)
        # Disjoint uniform inlet and peripheral return slits at the top.
        inlet = np.clip(x / self.inlet_width + 0.5, 0, 1)
        exhaust = (
            np.clip((x + 1) / 0.2, 0, 1) / 2
            + np.clip((x - 0.8) / 0.2, 0, 1) / 2
        )
        depth_shape = z * np.exp((z - 1) / self.penetration)
        roll = np.where((x == -1) | (x == 1) | (z == 0) | (z == 1), 0, roll)
        throughflow = (
            self.inflow / (np.pi / 2) * (exhaust - inlet) * depth_shape
        )
        return np.where((x == -1) | (x == 1), 0, roll + throughflow)

    def face_rates(self, grid):
        """Exact face-integrated signed outward volume per second."""
        x, _, z = grid.edges
        psi = self.streamfunction(x[:, None], z[None, :])
        return streamfunction_transfers(grid, psi, 1.0)

    def replay(self, nz, seconds, diffusivity, *, temperature, pressure, vapor):
        """Build grid forcing for prescribed T (K), p (Pa), vapor (kg/kg).

        Scalars or one value per cell are accepted for the three air properties.
        The wet-spectrum fit does not constrain T, p or vapor.
        """
        if (
            not np.isfinite([seconds, diffusivity]).all()
            or seconds <= 0
            or diffusivity < 0
        ):
            raise ValueError("require positive duration and nonnegative mixing")
        grid = chamber_grid(nz)
        rates = self.face_rates(grid)
        vol = grid.volume
        wind = np.column_stack(
            [
                (rates[:, 2 * a + 1] - rates[:, 2 * a])
                * grid.spacing[a]
                / (2 * vol)
                for a in range(3)
            ]
        )
        air = np.column_stack(
            (
                wind,
                *[
                    np.broadcast_to(v, vol.shape)
                    for v in (temperature, pressure, vapor)
                ],
            )
        )
        exchange = np.zeros_like(rates)
        for side in (0, 1, 4, 5):
            active = grid.neighbors[:, side] >= 0
            exchange[active, side] = (
                diffusivity
                * seconds
                * vol[active]
                / grid.spacing[side // 2] ** 2
            )
        diff = np.broadcast_to([diffusivity, 0, diffusivity], wind.shape)
        frame = GridInterval(
            0.0, seconds, air, rates * seconds, exchange, wind, diff
        )
        return GridReplay(
            grid, [frame], provenance=f"Π Chamber kinematic section {self!r}"
        )


def chamber_grid(nz):
    """Equal x/z spacing. Top contains both the inlet and the exhaust."""
    return FlowGrid(
        (2 * nz, 1, nz),
        ((-1, 1), (0, np.pi / 2), (0, 1)),
        ("closed", "closed", "closed", "closed", "closed", "open"),
    )
