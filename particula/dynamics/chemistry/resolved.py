"""Closed gas, bulk particle and reactive uptake in resolved boxes."""

import json
from dataclasses import astuple
from fractions import Fraction
from math import fsum

import numpy as np

from particula.box_process import BoxProcess
from particula.dynamics.chemistry.process import (
    _DEFAULT_SOLVER,
    ChemistrySolver,
    _integrate_problem,
)
from particula.dynamics.chemistry.resolved_binding import (
    BULK,
    GAS,
    UPTAKE,
    ResolvedBinding,
)
from particula.execution.ode import ODEProblem
from particula.particles._population import slot_density
from particula.util.constants import GAS_CONSTANT


def _carry_range(kinds, ng, width, compensate_bulk):
    """Select accepted RK23 roundoff for gas and/or particle inventories."""
    gas = GAS in kinds or UPTAKE in kinds
    particles = UPTAKE in kinds or (compensate_bulk and BULK in kinds)
    if particles:
        return (0 if gas else ng), width
    return 0, (ng if gas else 0)


class _BoxKinetics:
    """Scale each particle's integrated moles by its initial volume."""

    def __init__(self, bound, aerosol):
        particles = aerosol.particles
        masses = particles.masses[0]
        self.active = particles.population[0] > 0
        self.weights = slot_density(particles)[0]
        self.reference = (masses / particles.density).sum(axis=1)
        self.pm = np.asarray(bound.particle_masses)
        self.gm = np.asarray(bound.gas_masses)
        self.ng = self.gm.size
        self.partial_volume = self.pm / particles.density
        reference = np.where(self.active, self.reference, 1.0)
        self.initial = np.concatenate(
            (
                aerosol.gas.concentration[0] / self.gm,
                (masses / self.pm / reference[:, None]).ravel(),
            )
        )
        temp = aerosol.environment.temperature[0]
        a, exponent, energy, t_ref = np.asarray(bound.parameters).T
        self.k = (
            a
            * (temp / t_ref) ** exponent
            * np.exp(-energy / (GAS_CONSTANT * temp))
        )
        self.orders = np.asarray(bound.orders)
        self.net = np.asarray(bound.net)
        self.kinds = bound.kinds
        self.sources = bound.sources
        self.transport = bound.transport
        # Opposing gas fluxes can hide a weak gas reaction or uptake.
        # Group signed terms by mapped gas lane once per box.
        self.gas_terms: dict[int, list[tuple[int, int]]] = {}
        self.has_gas = GAS in self.kinds
        if self.has_gas:
            rows, lanes = np.nonzero(self.net[:, : self.ng])
            for r, lane in zip(rows, lanes, strict=True):
                self.gas_terms.setdefault(lane, []).append(
                    (r, bound.net[r][lane])
                )
        self.speed = np.sqrt(8 * GAS_CONSTANT * temp / (np.pi * self.gm))
        if not np.all(np.isfinite(self.k)):
            raise ValueError("nonfinite chemistry rate coefficient")

    def admissible(self, state):
        """Reject a negative concentration or an emptied active slot."""
        particle = state[self.ng :].reshape(-1, self.pm.size)
        return bool(
            np.all(np.isfinite(state))
            and np.all(state >= 0)
            and np.all(particle[self.active].sum(axis=1) > 0)
        )

    def _sum_gas_rates(self, dg, fluxes):
        """Combine gas and uptake fluxes in mol/m³-air/s for one stage."""
        for lane, terms in self.gas_terms.items():
            try:
                dg[lane] = fsum(nu * fluxes[r] for r, nu in terms)
            except OverflowError:
                # A partial sum can overflow before opposing terms cancel.
                # Sum the same finite float64 contributions exactly, then
                # round once. Nonfinite terms or overflow reject the trial.
                try:
                    total = sum(
                        Fraction(float(nu * fluxes[r])) for r, nu in terms
                    )
                    dg[lane] = float(total)
                except (OverflowError, ValueError) as error:
                    raise FloatingPointError("gas rate overflow") from error

    def rate(self, time, state):
        """Return gas mol/m³-air/s and material mol/m³-initial-particle/s."""
        gas = state[: self.ng]
        particle = state[self.ng :].reshape(-1, self.pm.size)
        dg = np.zeros_like(gas)
        fluxes = [0.0] * len(self.kinds) if self.has_gas else None
        dp = np.zeros_like(particle)
        active = self.active
        ratio = particle[active] @ self.partial_volume
        concentration = particle[active] / ratio[:, None]
        volume = self.reference[active] * ratio
        # Surface area of spheres with the instantaneous additive volume.
        radius = np.cbrt(volume * (3 / (4 * np.pi)))
        area = 4 * np.pi * radius**2
        for r, kind in enumerate(self.kinds):
            if kind == GAS:
                fluxes[r] = self.k[r] * np.prod(
                    gas ** self.orders[r, : self.ng]
                )
            elif kind == BULK:
                flux = (
                    self.k[r]
                    * ratio
                    * np.prod(
                        concentration ** self.orders[r, self.ng :], axis=1
                    )
                )
                dp[active] += flux[:, None] * self.net[r, self.ng :]
            else:
                source = self.sources[r]
                extent = (
                    (self.k[r] * self.speed[source] * 0.25) * gas[source] * area
                )
                if self.transport:
                    diffusion, gamma = self.transport[source]
                    if diffusion > 0:
                        # Fuchs–Sutugin, Pöschl et al. (2007), Eq. 19 with
                        # Particula's 0.283. Use q = D/Kn to avoid Kn².
                        q = self.speed[source] * radius / 3
                        factor = (0.75 * q + 0.283 * diffusion) / (
                            q + diffusion
                        )
                        extent *= diffusion / (diffusion + gamma * q * factor)
                uptake = self.weights[active] @ extent
                if fluxes is None:
                    dg[source] -= uptake
                else:
                    fluxes[r] = uptake
                dp[active] += (extent / self.reference[active])[
                    :, None
                ] * self.net[r, self.ng :]
        if fluxes is not None:
            self._sum_gas_rates(dg, fluxes)
        return np.concatenate((dg, dp.ravel()))

    def publish(self, aerosol, final):
        """Publish changed lanes and preserve inactive and inert values."""
        g = final[: self.ng]
        changed = g != self.initial[: self.ng]
        if np.any(changed):
            aerosol.gas.concentration[0, changed] = (
                g[changed] * self.gm[changed]
            )
        p = final[self.ng :].reshape(-1, self.pm.size)
        change = p != self.initial[self.ng :].reshape(p.shape)
        out = p * self.pm * self.reference[:, None]
        aerosol.particles.masses[0, change] = out[change]


class ResolvedChemistry(BoxProcess):
    """Couple a version-2 mechanism across gas and resolved particle masses.

    Bulk rates use mol/m³ of instantaneous particle material. Uptake uses
    a spherical collision area and mean molecular speed. An optional gas
    diffusivity (m²/s) limits the combined uptake at each current radius.
    RK23 absolute tolerances use mol/m³ of air for gas
    and mol/m³ of the initial particle volume for each process interval.
    """

    _namespace = "resolved_chemistry"
    _compensate_bulk = True

    def __init__(
        self,
        bound: ResolvedBinding,
        solver=_DEFAULT_SOLVER,
        *,
        name="resolved_chemistry",
        algorithm_mode="optimized",
    ):
        """Select the immutable layout and per-box adaptive controls."""
        if not isinstance(bound, ResolvedBinding) or not isinstance(
            solver, ChemistrySolver
        ):
            raise TypeError("expected a resolved binding and ChemistrySolver")
        if solver.method != "rk23" or isinstance(solver.atol, tuple):
            raise ValueError(
                "resolved chemistry requires RK23 and scalar molar atol"
            )
        if not isinstance(algorithm_mode, str) or algorithm_mode not in (
            "optimized",
            "reference",
        ):
            raise ValueError(
                "algorithm_mode must be 'optimized' or 'reference'"
            )
        self.bound = bound
        self.solver = solver
        self.algorithm_mode = algorithm_mode
        writes = ["particles.masses"]
        if GAS in bound.kinds or UPTAKE in bound.kinds:
            writes.append("gas.concentration")
        super().__init__(
            name=name,
            extension_id="particula.resolved_chemistry",
            reads=(
                "particles.masses",
                "particles.population",
                "particles.volume",
                "gas.concentration",
                "environment.temperature",
            ),
            writes=tuple(writes),
            representations=("particle_resolved",),
            parameters=self.configuration(),
        )

    def configuration(self):
        """Return restart identity including densities, mappings and solver."""
        b = self.bound
        base = (
            json.dumps(
                b.mechanism.to_dict(), sort_keys=True, separators=(",", ":")
            ),
            b.indices,
            b.gas_names,
            b.gas_masses,
            b.density,
            astuple(self.solver),
        )
        if self.algorithm_mode != "optimized":
            return (*base, self.algorithm_mode)
        return base

    def validate(self, aerosol):
        """Validate current representation, layout and inventories."""
        self.bound.validate(aerosol)

    def advance(self, aerosol, *, time, time_step, context):
        """Integrate one simultaneous closed material balance within a box."""
        kinetics = _BoxKinetics(self.bound, aerosol)
        start, stop = _carry_range(
            self.bound.kinds,
            kinetics.ng,
            kinetics.initial.size,
            self._compensate_bulk,
        )
        final, _ = _integrate_problem(
            ODEProblem(kinetics.rate, kinetics.admissible),
            kinetics.initial,
            time_step,
            self.solver,
            "resolved chemistry",
            compensate=slice(start, stop) if stop else None,
        )
        kinetics.publish(aerosol, final)
