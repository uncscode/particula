"""Two-column, one-particle transaction control in the live EAMxx fixture."""

import numpy as np
from particula.coupling.eamxx import GRAVITY
from particula.coupling.eamxx_reactive import ParticleExchange as Reactive


class ParticleExchange(Reactive):
    """One represented parcel moves east, carrying exactly 8 kg of water."""

    def restore(self, timestamp):
        """Resume the prescribed route and liquid at an accepted interval."""
        with np.load(self.directory / f"split-{timestamp}.npz") as state:
            if (
                state["timestamp"] != timestamp
                or state["phase"] != "prescribed"
            ):
                raise ValueError("mismatched prescribed restart")
            self.tick = int(state["tick"])
            self.liquid = float(state["liquid"])

    def step(self, timestamp, dt, fields):
        """Release, condense, cross and evaporate on successive callbacks."""
        self._catalog(fields)
        self.tick = getattr(self, "tick", -1) + 1
        before = getattr(self, "liquid", 0.0)
        # Host column indices and pressure layer on the regular test plane.
        x = 4 if self.tick < 2 else 5
        cell = (x, 4, 55)
        count = 1e18
        signed = {1: 8.0, 3: -8.0}.get(self.tick, 0.0)
        self.liquid = before + signed / count
        air = self.grid.gather(fields["pseudo_density"]) * self.area / GRAVITY
        qv, temp = (self.grid.gather(fields[k]) for k in ("qv", "T_mid"))
        # Pulse B once in one cell by converting half its A, mass for mass.
        b_in = self.grid.gather(fields["particula_vapor"])
        if self.tick == 0:
            a = self.grid.gather(fields["particula_precursor"])
            pulse = np.zeros_like(a)
            pulse[cell] = 0.5 * a[cell]
            fields["particula_precursor"][:] = (a - pulse)[self.grid.local]
            fields["particula_vapor"][:] = (b_in + pulse)[self.grid.local]
        net = np.zeros_like(air)
        net[cell] = signed
        carried = np.zeros_like(air)
        carried[cell] = self.liquid * count
        for key in (
            "nccn",
            "aero_tau_sw",
            "aero_g_sw",
            "aero_tau_lw",
            "particula_mass",
            "particula_num",
        ):
            fields[key][:] = 0.0
        fields["aero_ssa_sw"][:] = 1.0
        fields["particula_water"][:] = (carried / air)[self.grid.local]
        if self.rank == 0:
            path = self.directory / f"split-{timestamp}.npz"
            with path.with_suffix(".partial").open("wb") as out:
                np.savez(
                    out,
                    timestamp=timestamp,
                    phase="prescribed",
                    tick=self.tick,
                    liquid=self.liquid,
                    cell=cell,
                    count=count,
                    carried=carried,
                    donor=net,
                    b_in=b_in,
                    air=air,
                    qv=qv,
                    temperature=temp,
                    dt=dt,
                )
            path.with_suffix(".partial").replace(path)
        return net[self.grid.local], (net * self.latent)[self.grid.local]
