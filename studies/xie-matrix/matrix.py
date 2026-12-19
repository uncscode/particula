"""One- and two-population exchange with an explicit finite vapor reservoir.

The immobile limit is an adversarial control. A finite diffusivity variant
checks how quickly leakage through the less mobile population breaks the match.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from transport import Pathway, diagonalize, evolve, radial


def conductance(
    mass, diameter=200.0, alpha=1.0, density=1300.0, diffusivity=1e-5
):
    """Gas conductance (s^-1) for the full population at reference conditions."""
    field = Pathway(
        np.array([298.0]), np.array([mass]), np.array([1013.0]), np.ones(1), 1.0
    )
    return field.grid(1, diameter, alpha, diffusivity, density)[-1][0]


@dataclass(frozen=True)
class Host:
    """Identical radii, unequal internal transport, one K and one gas pool."""

    c: float
    mobile: float = 1.0
    alpha: float = 1.0
    db: float = 0.0
    grid_power: float = 1.0

    def __post_init__(self):
        if not (
            0 <= self.mobile <= 1
            and self.c > 0
            and 0 < self.alpha <= 1
            and self.db >= 0
        ):
            raise ValueError("Check positive K, fractions and diffusion.")

    def operator(self, mass, k, radius, n, wall=0.0):
        """Build slow shells | gas | well-mixed mode. Exclude frozen nodes."""
        a = self.mobile
        b = 1 - a
        q = self.c / mass
        if b > 0 and self.db > 0:
            weights, edges = radial(n, radius, self.db, q, k, self.grid_power)
        else:
            weights, edges = np.empty(0), np.empty(0)
        capacity = np.r_[b * weights, q]
        conduct = np.asarray(b * edges)
        gas = len(weights)
        if a > 0:
            capacity = np.r_[capacity, a]
            conduct = np.r_[conduct, a * k * q]
        return gas, diagonalize(capacity, conduct, wall, gas)

    def transfer(
        self,
        times,
        mass=5.0,
        diameter=200.0,
        n=192,
        wall=0.0,
        density=1300.0,
        diffusivity=1e-5,
    ):
        """Opposite-phase amounts per initial dose for the two tracer starts."""
        k = conductance(mass, diameter, self.alpha, density, diffusivity)
        gas, system = self.operator(mass, k, diameter * 0.5e-9, n, wall)
        particle = system[0] ** 2
        particle[gas] = 0
        vapor = np.zeros_like(particle)
        vapor[gas] = 1
        release = evolve(particle, times, system)
        uptake = evolve(vapor, times, system)
        u = uptake.sum(axis=-1) - uptake[..., gas]
        e = release[..., gas]
        # Count frozen particle mass separately. Lost mass is never escape.
        remaining = release.sum(axis=-1) - e + 1 - particle.sum()
        assert min(release.min(), uptake.min()) > -1e-9
        assert (
            max(release.sum(axis=-1).max(), uptake.sum(axis=-1).max())
            < 1 + 1e-8
        )
        assert np.allclose(e * mass, self.c * u, rtol=1e-7, atol=1e-10)
        assert np.max(u) <= mass / (mass + self.c) + 1e-8
        return e, u, remaining

    def plume(
        self,
        initial=5.0,
        hours=3.0,
        rate=0.43,
        diameter=200.0,
        n=48,
        steps=120,
        gas_ratio=None,
        background=0.0,
    ):
        """Exponential dilution, well-mixed entrainment, ambient concentration.

        Tracer inventory per conserved gas. When background > 0, the new
        matrix is unlabelled and exchanges in a separate, well-mixed class.
        This variant is restricted to a wholly mixed or a frozen second mode.
        """
        if background and self.db:
            raise ValueError(
                "Background sensitivity uses only the frozen limit."
            )
        k = conductance(1.0, diameter, self.alpha)
        dt = hours * 3600 / steps
        start_ratio = self.c / initial if gas_ratio is None else gas_ratio
        total = 1 + start_ratio
        mobile = self.mobile
        record = [(0.0, initial, 1.0, start_ratio)]
        if self.db == 0 or self.mobile == 1:
            p = mobile
            frozen = 1 - mobile
            for j in range(steps):
                dil = np.exp(-rate * hours * (j + 0.5) / steps)
                accessible = mobile * initial * dil + background * (1 - dil)
                target = (total - frozen) * accessible / (accessible + self.c)
                p += (target - p) * (-np.expm1(-dt * k * (accessible + self.c)))
                m = initial * np.exp(-rate * hours * (j + 1) / steps)
                record.append(((j + 1) * dt, m, p + frozen, total - p - frozen))
        else:
            state = None
            for j in range(steps):
                mass = initial * np.exp(-rate * hours * (j + 0.5) / steps)
                gas, system = self.operator(
                    mass, k * mass, diameter * 0.5e-9, n
                )
                if state is None:
                    state = system[0] ** 2
                    state[gas] = start_ratio
                state = evolve(state, dt, system)
                p = state.sum() - state[gas]
                record.append(
                    (
                        (j + 1) * dt,
                        initial * np.exp(-rate * hours * (j + 1) / steps),
                        p,
                        state[gas],
                    )
                )
        arr = np.array(record)
        assert np.max(abs(arr[:, 2] + arr[:, 3] - total)) < 1e-7
        assert arr.min() >= -1e-10
        return arr


def match_mixture(c, high=13.0, mass=5.0, diameter=200.0):
    """Match all release times at one final mass, by amplitude and rate."""
    if c >= high:
        raise ValueError("Use a higher rival K.")
    a = 1 / (1 + mass * (1 / c - 1 / high))
    reference = conductance(mass, diameter) * (1 + c / mass)

    def gap(alpha):
        return (
            conductance(mass, diameter, alpha) * (a + high / mass) - reference
        )

    alpha = brentq(gap, 1e-8, 1.0)
    return Host(high, a, alpha)
