"""Record three independent carrier inventories on the CASS periodic plane."""

import os
from pathlib import Path

import numpy as np
from particula.coupling.eamxx import FEEDBACK, GRAVITY, TRACERS, advance_ratios
from particula.coupling.eamxx_grid import PeriodicPlane, advect, air_transfers


def nest_totals(mass, air, target, refinement):
    """Match parent inventories while preserving child shares."""
    nx, ny, nz, ns = target.shape
    blocks = mass.reshape(nx, refinement, ny, refinement, nz, ns)
    totals = blocks.sum(axis=(1, 3), keepdims=True)
    child_air = air.reshape(nx, refinement, ny, refinement, nz, 1)
    shares = child_air / child_air.sum(axis=(1, 3), keepdims=True)
    # An empty parent can receive material during the preceding host transport.
    shares = np.divide(
        blocks,
        totals,
        out=np.broadcast_to(shares, blocks.shape).copy(),
        where=totals > 0,
    )
    return (shares * target[:, None, :, None]).reshape(mass.shape)


class AlignedExchange:
    """Probe EAMxx carriers with aerosol forcing disabled."""

    def __init__(
        self,
        mode,
        directory,
        rank,
        gids,
        input_dir,
        uptake_rate,
        x,
        y,
        communicator,
        refinement,
        offset,
        pulse_time,
        feedback,
    ):
        """Copy the column coordinates and IDs owned by this MPI rank."""
        self.directory = Path(directory)
        self.rank = rank
        self.rate = uptake_rate
        self.gids, self.x, self.y = (
            np.array(a, copy=True) for a in (gids, x, y)
        )
        self.pulse_time = pulse_time
        self.split_reference = os.environ.get("EAMXX_SPLIT_REFERENCE")
        self.grid = None
        if os.environ.get("EAMXX_NESTED_PROBE") == "1":
            from mpi4py import MPI

            if offset != 0 or refinement != 2:
                raise ValueError("nested probe needs aligned 2x2 children")
            self.grid = PeriodicPlane(
                MPI.Comm.f2py(communicator), x, y, refinement, offset
            )

    def nested_update(self, fields, dt):
        """Advance fine inventories, fit host totals, react and return."""
        g = self.grid
        host = g.gather(np.stack([fields[k] for k in TRACERS], axis=-1))
        host_air = g.gather(fields["pseudo_density"]) * (
            np.prod(g.spacing) * g.refinement**2 / GRAVITY
        )
        air = g.fine(host_air) / g.refinement**2
        wind = g.fine(g.gather(fields["horiz_winds"].swapaxes(1, 2)))
        if g.ratios is None:
            q = g.fine(host)
        else:
            flux = air_transfers(
                g.air, air, (g.winds + wind) / 2, g.spacing, dt
            )
            q, _ = advect(g.ratios, g.air, air, flux)
        target = host * host_air[..., None]
        predicted = q * air[..., None]

        def to_host(mass):
            return (g.coarse(mass) * g.refinement**2 / host_air[..., None])[
                g.local
            ]

        fitted = nest_totals(predicted, air, target, g.refinement)
        q = fitted / air[..., None]
        q[..., 1], q[..., 2] = advance_ratios(
            *np.moveaxis(q, -1, 0), self.rate, dt
        )
        g.ratios, g.air, g.winds = q, air, wind
        returned = to_host(q * air[..., None])
        for i, name in enumerate(TRACERS):
            fields[name][:] = returned[..., i]
        return {
            "prediction": to_host(predicted),
            "reconciled": to_host(fitted),
            "returned": returned,
        }

    def seed_split_reference(self, timestamp, fields):
        """Start native passive tracers from the exact split release amounts."""
        with np.load(self.split_reference, allow_pickle=False) as src:
            if str(src["timestamp"]) != timestamp or np.any(src["gain"]):
                raise ValueError("expected the initial split release")
            air = src["air"]
            local = ((self.x / 5000).astype(int), (self.y / 5000).astype(int))
            for name, weights in (
                ("particula_num", src["count"]),
                ("particula_mass", src["count"] * src["mass"]),
            ):
                amount = np.bincount(
                    src["cells"], weights=weights, minlength=air.size
                )
                fields[name][:] = (amount.reshape(air.shape) / air)[local]
            fields["particula_vapor"][:] = (src["gas_in"] / air)[local]

    def step(self, timestamp, dt, fields):
        """Record incoming carriers, then apply optional vapor uptake."""
        if timestamp == self.pulse_time and self.split_reference:
            self.seed_split_reference(timestamp, fields)
        elif timestamp == self.pulse_time:
            # Horizontal centres and widths in m, pressure parameters in Pa.
            plumes = (
                (45000, 25000, 6000, 85000, 6500),
                (15000, 38000, 4500, 92000, 3500),
                (8000, 12000, 7000, 65000, 8500),
            )
            for name, (xc, yc, width, pc, pw) in zip(
                TRACERS, plumes, strict=True
            ):
                dx = (self.x - xc + 25000) % 50000 - 25000
                dy = (self.y - yc + 25000) % 50000 - 25000
                exponent = ((dx**2 + dy**2) / width**2)[:, None]
                exponent = exponent + ((fields["p_mid"] - pc) / pw) ** 2
                fields[name][:] *= 0.001 + np.exp(-0.5 * exponent)
        for name in FEEDBACK:
            fields[name][:] = float(name == "aero_ssa_sw")
        incoming = np.stack([fields[k] for k in TRACERS], axis=-1)
        diagnostics = self.nested_update(fields, dt) if self.grid else {}
        with (self.directory / f"probe-{timestamp}-r{self.rank}.npz").open(
            "xb"
        ) as out:
            np.savez(
                out,
                gids=self.gids,
                x=self.x,
                y=self.y,
                dt=dt,
                dp=fields["pseudo_density"],
                pressure=fields["p_mid"],
                winds=fields["horiz_winds"].swapaxes(1, 2),
                ratios=incoming,
                **diagnostics,
            )
        if self.rate and self.grid is None:
            mass, vapor = advance_ratios(
                *(fields[k] for k in TRACERS), self.rate, dt
            )
            fields["particula_mass"][:] = mass
            fields["particula_vapor"][:] = vapor
