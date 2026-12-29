"""Spontaneous particle breakup on a discrete mass grid (Theory §5.5).

The loss and daughter terms follow Eqs. 5.5.1.1–2, with the mass condition
of Gabriel and Salvarani (2016), https://arxiv.org/abs/1309.2480.
"""

from collections.abc import Callable
from fractions import Fraction

import numpy as np
from numpy.typing import ArrayLike, NDArray

from particula.runnable import RunnableABC


def _nonnegative(name: str, values: ArrayLike) -> NDArray[np.float64]:
    """Own finite real values without silently dropping masks or phase."""
    if np.ma.is_masked(values) or np.asarray(values).dtype.kind not in "iuf":
        raise ValueError(f"{name} must be real and unmasked")
    result = np.array(values, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(result)) or np.any(result < 0):
        raise ValueError(f"{name} must be finite and nonnegative")
    return result


def _yields(mass, density):
    """Integrate one column per parent, keeping both daughter moments."""
    # A fine mode may contribute many pieces but almost no mass. Halve
    # the cutoff to eps² so even a density proportional to 1/sqrt(m)
    # has only order eps of its count in the final interval to zero.
    # Limit the largest span to 1/16 of the cutoff. Refining the
    # resolved bins cannot improve quadrature for the first parent.
    fine_edges = np.concatenate(
        (
            np.ldexp(mass[0], np.arange(-2 * np.finfo(float).nmant, -4)),
            mass[0] * (np.arange(1, 17) / 16),
        )
    )
    split = fine_edges.size
    edges = np.concatenate(([0.0], fine_edges, mass[1:]))
    nodes, weights = np.polynomial.legendre.leggauss(64)
    fraction = (nodes + 1) / 2
    width = np.diff(edges)[:, None]
    samples = edges[:-1, None] + width * fraction
    resolved = np.zeros((mass.size, mass.size))
    fines = np.zeros((2, mass.size))
    for j, parent in enumerate(mass):
        points = samples[: split + j]
        values = _nonnegative(
            "daughter_density", density(points.copy(), float(parent))
        )
        if values.ndim and values.shape != points.shape:
            raise ValueError("daughter_density must match daughter masses")
        pieces = values * width[: split + j] * (weights / 2)
        fines[0, j] = pieces[:split].sum()
        # A singular law can close mass even when its count diverges.
        # Reject appreciable yield in the last interval next to zero.
        if pieces[0].sum() > 1e-12 * fines[0, j]:
            raise ValueError(f"unresolved daughter count near zero at bin {j}")
        fines[1, j] = (pieces[:split] * points[:split]).sum()
        # A resolved daughter at fraction f of the span contributes 1-f
        # and f pieces to the endpoints, preserving both number and mass.
        resolved[:j, j] = pieces[split:] @ (1 - fraction)
        resolved[1 : j + 1, j] += pieces[split:] @ fraction
        recovered = mass[: j + 1] @ resolved[: j + 1, j] + fines[1, j]
        if not np.isclose(recovered, parent, rtol=1e-12, atol=0):
            raise ValueError(
                f"daughter_density must recover parent mass at bin {j}"
            )
        # Remove quadrature roundoff only after checking the physical law.
        resolved[: j + 1, j] *= parent / recovered
        fines[:, j] *= parent / recovered
    return resolved, fines


def _project(matrix, mantissa, exponent, diagonal=None):
    """Apply daughter yields, optionally subtracting one parent per event."""

    def multiply(events):
        result = matrix @ events
        if diagonal is not None:
            result += diagonal * events
        return result

    # Scale tiny events separately. A decaying tail must not force the
    # entire grid onto the exceptional path, and a large yield can make
    # even a below-range event count observable.
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        events = np.ldexp(mantissa, exponent)
        if np.all(np.isfinite(events)):
            tiny = (mantissa != 0) & (events < np.finfo(float).tiny)
            if np.any(tiny):
                events[tiny] = 0
                shift = np.finfo(float).minexp
                scaled = np.ldexp(np.where(tiny, mantissa, 0), exponent - shift)
                result = multiply(events) + np.ldexp(multiply(scaled), shift)
            else:
                result = multiply(events)
            if np.isfinite(result).all():
                return result

    # Only in the exceptional range, delay rounding until after summing
    # each row. Fraction works even where longdouble has float64 range.
    weights = [
        Fraction(float(value)) * Fraction(2) ** int(power)
        for value, power in zip(mantissa, exponent, strict=True)
    ]
    result = np.empty(len(matrix))
    for i, row in enumerate(matrix):
        total = Fraction(0)
        if diagonal is not None:
            total = Fraction(float(diagonal[i])) * weights[i]
        for j in np.flatnonzero(row):
            total += Fraction(float(row[j])) * weights[j]
        try:
            result[i] = float(total)
        except OverflowError as error:
            raise FloatingPointError(
                "breakup products exceed numeric range"
            ) from error
    return result


class Breakup(RunnableABC):
    """Break neutral particles into smaller pieces in discrete CPU bins.

    Use a fresh instance per simulation. All boxes use the same mass grid
    and rates. Within each box, every bin must have the same fixed material
    mass fractions. Only represented counts change. Inherited ``rate``
    returns the net resolved tendency in m⁻³ s⁻¹, shape (boxes, bins).

    Args:
        mass: Strictly increasing positive bin masses in kg, shape (bins,).
            The first mass is the cutoff for unresolved fragments.
        breakup_rate: Nonnegative rates in s⁻¹, shape (bins,). For explicit
            Euler stepping, each rate times the substep in seconds must
            be at most one, including in initially empty bins.
        daughter_density: Function of a 2-D array of daughter masses and
            a scalar parent mass (both kg). Return nonnegative pieces per
            kg as a scalar or matching array. Use a smooth density whose
            mass integral recovers each parent to 1e-12 relative accuracy
            with 64-point Gauss–Legendre quadrature per interval. Require
            finite yield with at most 1e-12 of the estimated fine pieces
            below 2⁻¹⁰⁴ times the cutoff.
        daughter_yield: Optional independent expected pieces per burst,
            shape (bins,). Supply this to reject a mismatch in the number
            integral, which the mass check alone cannot detect.

    Each successful substep accumulates the number and mass crossing below
    the cutoff. Fines do not break again. Read both counters alongside the
    remaining bin inventory. Neither counter is part of the aerosol.
    """

    def __init__(
        self,
        *,
        mass: ArrayLike,
        breakup_rate: ArrayLike,
        daughter_density: Callable[[NDArray[np.float64], float], ArrayLike],
        daughter_yield: ArrayLike | None = None,
    ) -> None:
        """Integrate the supplied daughter law once on the fixed grid."""
        self._mass = _nonnegative("mass", mass)
        if (
            self._mass.ndim != 1
            or not self._mass.size
            or self._mass[0] <= 0
            or np.any(np.diff(self._mass) <= 0)
        ):
            raise ValueError("mass must be positive and strictly increasing")
        self._rates = _nonnegative("breakup_rate", breakup_rate)
        if self._rates.shape != self._mass.shape:
            raise ValueError("supply one breakup_rate per bin")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            self._resolved, self._unresolved = _yields(
                self._mass, daughter_density
            )
        if daughter_yield is not None:
            expected = _nonnegative("daughter_yield", daughter_yield)
            actual = self._resolved.sum(axis=0) + self._unresolved[0]
            if expected.shape != self._mass.shape or not np.allclose(
                actual, expected, rtol=1e-12, atol=0
            ):
                raise ValueError("daughter_density must match daughter_yield")
        # Keep only one dense matrix. At nearly complete same-bin return,
        # subtracting one from the yield loses the net loss. The fraction
        # of mass sent to smaller sizes gives that loss directly.
        self._same_bin = self._resolved.diagonal().copy()
        np.fill_diagonal(self._resolved, 0)
        self._net_loss = (
            self._mass @ self._resolved + self._unresolved[1]
        ) / self._mass
        self._fines = np.empty((0, 2))
        self._composition: NDArray[np.float64] | None = None

    @property
    def fines_number(self) -> NDArray[np.float64]:
        """Cumulative pieces per box, empty until first positive step."""
        return self._fines[:, 0].copy()

    @property
    def fines_mass(self) -> NDArray[np.float64]:
        """Cumulative kg per box, empty until first positive step."""
        return self._fines[:, 1].copy()

    def _writer_fields(self, aerosol):
        return ("particles.population",)

    def _validate_batch(self, aerosol):
        particles = aerosol.particles
        if particles.distribution_type != "discrete":
            raise ValueError("breakup requires discrete bins")
        if np.any(particles.charge) or aerosol.fields.particle_names():
            raise ValueError("breakup requires neutral bins without tracers")
        if particles.n_particles != self._mass.size or not np.allclose(
            particles.total_mass, self._mass, rtol=1e-14, atol=0
        ):
            raise ValueError("particle masses must match the breakup grid")
        fractions = particles.mass_fractions
        reference = (
            fractions[:, :1] if self._composition is None else self._composition
        )
        if reference.shape != fractions[:, :1].shape or not np.allclose(
            fractions, reference, rtol=1e-14, atol=0
        ):
            raise ValueError("breakup requires fixed composition in each box")

    def _rate_box(self, aerosol):
        particles = aerosol.particles
        count, nc = np.frexp(particles.population[0])
        rate, nr = np.frexp(self._rates)
        volume, nv = np.frexp(particles.volume[0])
        return _project(
            self._resolved, count * rate / volume, nc + nr - nv, -self._net_loss
        )

    def _execute_box(self, aerosol, time_step, sub_steps=1):
        if time_step == 0:
            return aerosol
        particles = aerosol.particles
        counts = particles.population[0]
        # Compare the gross fraction before crediting same-bin remnants.
        # Keep its exponent separate so a tiny fraction can still remove
        # a representable number of parents from a large bin.
        with np.errstate(over="ignore", under="ignore"):
            if np.any(self._rates * time_step > 1):
                raise ValueError(
                    "breakup would exhaust parents, use a smaller step"
                )
        with np.errstate(over="raise", invalid="raise"):
            count, nc = np.frexp(counts)
            rate, nr = np.frexp(self._rates)
            step, ns = np.frexp(time_step)
            mantissa = count * (rate * step)
            exponent = nc + nr + ns
            events = np.ldexp(mantissa, exponent)
            counts[:] = (counts - events) + _project(
                self._resolved, mantissa, exponent, self._same_bin
            )
            self._fines = _project(self._unresolved, mantissa, exponent)
        if self._composition is None:
            self._composition = particles.mass_fractions[:, :1].copy()
        return aerosol

    def _prepare_commit(self, workers, uses_context):
        fines = np.stack([worker._fines for worker in workers])
        composition = self._composition
        if composition is None:
            composition = np.concatenate([w._composition for w in workers])
        else:
            with np.errstate(over="raise"):
                fines += self._fines

        def commit():
            self._fines = fines
            self._composition = composition

        return commit
