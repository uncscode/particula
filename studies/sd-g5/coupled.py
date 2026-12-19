"""Small closed-box CPU paths with continuous growth and individual jumps."""

from dataclasses import dataclass, replace
from itertools import combinations
from math import cbrt, exp, fsum, hypot, isfinite, pi, sqrt, ulp

import numpy as np
from event_clock import _cumulative_rates, _integrate, _select
from growth import (
    DENSITY,
    TEMPERATURE,
    VISCOSITY,
    Chamber,
    _check_phase,
    _check_reservoirs,
    wet_flux,
)
from scipy.constants import Boltzmann

AIR_PATH = 6.502269421801076e-8  # m at the dry control's 293 K and 101325 Pa
KT = Boltzmann * TEMPERATURE


def _transport(mass):
    volume = sum(mass / DENSITY)
    radius = cbrt(3 * volume / (4 * pi))
    kn = AIR_PATH / radius
    slip = 1 + kn * (1.257 + 0.4 * exp(-1.1 / kn))
    diffusion = KT * slip / (6 * pi * VISCOSITY * radius)
    speed = sqrt(8 * KT / (pi * sum(mass)))
    path = 8 * diffusion / (pi * speed)
    # Rationalized Fuchs collection length, as in the dry control.
    diameter = 2 * radius
    diagonal = hypot(diameter, path)
    total = diameter + path + diagonal
    gap = 2 * diameter * path / total
    reach = (path + path**2 / (diagonal + diameter)) / 2 + gap**2 / (6 * total)
    return radius, diffusion, reach, speed


def brownian(time_s, left, right):
    """Return K (m³/s) for instantaneous [A, B, film] masses in kg."""
    r, d, g, v = _transport(left)
    s, e, h, u = _transport(right)
    continuum = 4 * pi * (d + e) * (r + s + hypot(g, h))
    ballistic = pi * (r + s) ** 2 * hypot(v, u)
    return 1 / (1 / continuum + 1 / ballistic)


@dataclass(frozen=True)
class Frame:
    """Post-jump state (pre-jump pair indices) or observation (pair=None).

    Each row is exactly one uncharged individual. Only its two integer
    monomer counts and continuous film can change.
    """

    time_s: float
    tags: tuple[tuple[int, int], ...]
    film_kg: np.ndarray
    gas_kg_m3: np.ndarray
    uptake_kg: float
    release_kg: float
    pair: tuple[int, int] | None = None


def _flight(box, state, end, draw, flux, kernel, growth_rtol, clock_rtol):
    """Integrate the triangular growth/hazard system up to one stop."""
    start = state.time_s
    duration = end - start
    pairs = list(combinations(range(len(state.tags)), 2))

    def absolute(dt):
        return end if dt == duration else start + dt

    def exchange(dt, cores, film, vapor):
        return flux(absolute(dt), cores, film, vapor)

    def solve(dt, dense):
        return box._solve(
            state.film_kg,
            state.gas_kg_m3,
            dt,
            growth_rtol,
            exchange,
            dense=dense,
        )

    def accepted(solution):
        # Check the first exchange before a merge can mask a lost debit.
        # Later intervals use their own balance and cumulative direction.
        first_exchange = state.uptake_kg == state.release_kg == 0
        return box._accepted(solution, check_sign=first_exchange)

    def rates(dt, values):
        _check_reservoirs(values[:-2])
        mass = np.column_stack((box.cores_kg, values[:-4]))
        return _cumulative_rates(
            pairs,
            lambda i, j: kernel(absolute(dt), mass[i], mass[j]),
            box.volume_m3,
        )

    solution = solve(duration, bool(pairs))
    if not pairs:
        return end, *accepted(solution), None, None

    threshold, uniform = draw
    dt, remaining = _integrate(
        lambda t: rates(t, solution.sol(t))[-1],
        0.0,
        duration,
        threshold,
        clock_rtol,
    )
    if remaining:
        return end, *accepted(solution), None, (remaining, uniform)
    if absolute(dt) <= start:
        raise RuntimeError("Event cannot advance absolute time")
    if dt < duration:
        # Dense gross transfers need not be monotone. End RK23 on an
        # accepted step and rebuild the instantaneous CDF there.
        solution = solve(dt, False)
    values, rounding = accepted(solution)
    pair = _select(pairs, rates(dt, values), uniform)
    return absolute(dt), values, rounding, pair, None


def _merge(tags, film, pair):
    i, j = pair
    product = tuple(a + b for a, b in zip(tags[i], tags[j], strict=True))
    tags = tags[:i] + (product,) + tags[i + 1 : j] + tags[j + 1 :]
    film[i] += film[j]
    return tags, np.delete(film, j), 0.5 * ulp(film[i])


def _inventory(tags):
    return tuple(map(sum, zip(*tags, strict=True)))


def _audit(initial, state, box, jumps, rounding):
    """Check the entire path from its initial state, including the last jump."""
    if not len(state.film_kg) == len(state.tags) == len(initial.tags) - jumps:
        raise ArithmeticError("Individual number debit")
    if _inventory(state.tags) != _inventory(initial.tags):
        raise ArithmeticError("Core imbalance")
    lane = box.vapor_lane
    if state.gas_kg_m3[1 - lane] != initial.gas_kg_m3[1 - lane]:
        raise ArithmeticError("Inert gas changed")
    _check_reservoirs(state.film_kg)
    _check_reservoirs(state.gas_kg_m3)
    gain = fsum([*state.film_kg, *(-initial.film_kg)])
    loss = box.volume_m3 * (initial.gas_kg_m3[lane] - state.gas_kg_m3[lane])
    _check_phase(gain, rounding[0], state.uptake_kg, state.release_kg)
    _check_phase(loss, rounding[1], state.uptake_kg, state.release_kg)


def _draw(draws):
    threshold, uniform = next(draws, (0, 0))
    if not isfinite(threshold) or threshold <= 0 or not 0 <= uniform < 1:
        raise ValueError("Expected a positive threshold and uniform in [0, 1)")
    return threshold, uniform


def simulate(
    tags,
    unit_kg,
    film_kg,
    gas_kg_m3,
    *,
    volume_m3,
    vapor_lane,
    times,
    draws,
    flux=wet_flux,
    kernel=brownian,
    growth_rtol=1e-11,
    clock_rtol=1e-13,
):
    """Return event and observation frames in order, starting at t=0.

    Supply positive increasing observation times (s) and independent
    (Exp(1), uniform) draws, one per race. See README.md for SI conventions.
    """
    tags = tuple(tuple(row) for row in tags)
    if not tags or any(
        len(tag) != 2
        or any(type(n) is not int or n < 0 for n in tag)
        or not sum(tag)
        for tag in tags
    ):
        raise ValueError("Expected integer A,B counts and a nonempty core")
    unit = np.asarray(unit_kg, dtype=float)
    if unit.shape != (2,) or not np.isfinite(unit).all() or min(unit) <= 0:
        raise ValueError("Expected two positive monomer masses")
    if not 100 * ulp(1.0) <= clock_rtol < 1:
        raise ValueError("Invalid clock tolerance")
    times = tuple(times)
    if not times or not all(
        isfinite(t) and t > prev
        for t, prev in zip(times, (0, *times[:-1]), strict=True)
    ):
        raise ValueError("Expected increasing positive observation times")

    initial = state = Frame(
        0.0, tags, np.array(film_kg, float), np.array(gas_kg_m3, float), 0, 0
    )
    frames = []
    draws = iter(draws)
    draw = None
    jumps = 0
    rounding = np.zeros(2)
    uptake, release = [], []
    for end in times:
        while state.time_s < end:
            if len(tags) > 1 and draw is None:
                draw = _draw(draws)
            box = Chamber(unit * tags, volume_m3, vapor_lane)
            time, values, bounds, pair, draw = _flight(
                box, state, end, draw, flux, kernel, growth_rtol, clock_rtol
            )
            film = values[:-4]
            rounding += bounds
            uptake.append(values[-2])
            release.append(values[-1])
            if pair is not None:
                tags, film, error = _merge(tags, film, pair)
                rounding[0] += error
                jumps += 1
            state = Frame(
                time,
                tags,
                film,
                values[-4:-2],
                fsum(uptake),
                fsum(release),
                pair,
            )
            _audit(initial, state, box, jumps, rounding)
            if pair is not None:
                frames.append(state)
        frames.append(
            replace(
                state,
                pair=None,
                film_kg=state.film_kg.copy(),
                gas_kg_m3=state.gas_kg_m3.copy(),
            )
        )
    return frames
