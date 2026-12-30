"""Offline synthetic NO2 box. Time in SI seconds, amounts in initial-air ppb."""

from dataclasses import dataclass
from math import pi, sin

import numpy as np
from particula.util.constants import AVOGADRO_NUMBER, BOLTZMANN_CONSTANT
from scipy.integrate import solve_ivp

from .rates import STRESSES, coefficients

SCHEMA = "particula.sunlight.synthetic-oxygen/1"
ORIGIN_UTC = "2025-07-01T06:00:00Z"
VOLUME_M3 = 0.25
DRY = {
    "reference": (275.154, 79397),
    "1km": (281.7, 89879.999),
    "2km": (275.2, 79500),
    "3km": (268.7, 70120.001),
}
MIXTURES = {"clean": (0, 20, 0), "background": (0, 20, 40), "dark": (5, 20, 40)}
OXYGEN = 0.2095e9
BOUNDARIES = (0, 21600, 64800, 86400)
# Enabled atom sinks after stabilization, in channel order.
MODES = {
    "prompt": (0, 0, 0, 0),
    "delay": (0, 0, 0, 0),
    "abstraction": (0, 0, 1, 0),
    "return": (0, 1, 0, 0),
    "association": (0, 0, 0, 1),
    "without_association": (1, 1, 1, 0),
    "all": (1, 1, 1, 1),
}
SPECIES = ("NO", "NO2", "O3", "O2", "O", "NO3")
CHANNELS = (
    "light",
    "stabilization",
    "titration",
    "ozone_loss",
    "return",
    "abstraction",
    "association",
    "thermal",
)
NET = np.array(
    [
        [1, -1, 0, 0, 1, 0],
        [0, 0, 1, -1, -1, 0],
        [-1, 1, -1, 1, 0, 0],
        [0, 0, -1, 2, -1, 0],
        [-1, 1, 0, 0, -1, 0],
        [1, -1, 0, 1, -1, 0],
        [0, -1, 0, 0, -1, 1],
        [0, -1, -1, 1, 0, 1],
    ],
    dtype=float,
)
PROMPT = NET.copy()
PROMPT[0] += NET[1]
# Six species (O2 stored as change), eight gross extents, integrated J.
ATOL = np.full(15, 1e-11)
ATOL[4] = 1e-17


@dataclass(frozen=True)
class Case:
    """Only the specified synthetic day inputs are admitted."""

    mode: str
    mixture: str
    peak: float
    dry: str = "reference"
    stress: str = "central"
    thermal: bool = False

    def __post_init__(self):
        """Reject unlisted inputs before integration."""
        if (
            self.mode not in MODES
            or self.mixture not in MIXTURES
            or self.dry not in DRY
            or self.stress not in STRESSES
            or type(self.thermal) is not bool
            or type(self.peak) not in (float, int)
            or self.peak
            not in ((0,) if self.mixture == "dark" else (0.001, 0.01))
        ):
            raise ValueError("unknown synthetic case")
        if self.thermal and (
            self.stress != "central" or self.dry != "reference"
        ):
            raise ValueError("thermal challenge requires central reference")

    @property
    def scale(self):
        """Molecules/cm³ per initial-air ppb at fixed volume."""
        temperature, pressure = DRY[self.dry]
        return pressure * 1e-15 / (BOLTZMANN_CONSTANT * temperature)

    @property
    def initial(self):
        """Return a fresh initial state with zero atoms, storage and extents."""
        state = np.zeros(15)
        state[:3] = MIXTURES[self.mixture]
        return state

    @property
    def net(self):
        """Channel-by-species signed changes per event."""
        return PROMPT if self.mode == "prompt" else NET

    def light(self, time):
        """Imposed NO2 photolysis (1/s) with exact dark edges."""
        if 21600 < time < 64800:
            return self.peak * sin(pi * (time - 21600) / 43200)
        return 0.0


def derivative(case, state, light):
    """Return ppb/s and dose/s. Implicit trial stages can be signed."""
    no, dioxide, ozone, delta, atom, _ = state[:6]
    change = state[:6].sum() - sum(MIXTURES[case.mixture])
    scale = case.scale
    k = coefficients(DRY[case.dry][0], (1e9 + change) * scale, case.stress)
    loss, back, abstract, store = MODES[case.mode]
    flux = np.array(
        [
            light * dioxide,
            k.stabilization
            * scale
            * atom
            * (OXYGEN + delta)
            * (case.mode != "prompt"),
            k.titration * scale * no * ozone,
            k.ozone_loss * scale * atom * ozone * loss,
            k.return_no * scale * atom * no * back,
            k.abstraction * scale * atom * dioxide * abstract,
            k.association * scale * atom * dioxide * store,
            k.thermal * scale * dioxide * ozone * case.thermal,
        ]
    )
    return np.concatenate((flux @ case.net, flux, [light]))


def prompt_jacobian(case, time, state):
    """Differentiate the active prompt fluxes without probing inert columns."""
    if case.mode != "prompt":
        raise ValueError("prompt Jacobian requires prompt mode")
    no, dioxide, ozone = state[:3]
    # Both active pair coefficients are independent of collider density.
    scale = case.scale
    k = coefficients(DRY[case.dry][0], 1e9 * scale, case.stress)
    flux = np.zeros((8, 15))
    flux[0, 1] = case.light(time)
    flux[2, [0, 2]] = k.titration * scale * np.array([ozone, no])
    if case.thermal:
        flux[7, [1, 2]] = k.thermal * scale * np.array([ozone, dioxide])
    return np.vstack((case.net.T @ flux, flux, np.zeros(15)))


def _check_dark(case, states, seconds):
    """Audit the day clock and light counters independently of atom decay."""
    # Pulse controls have no day clock. After sunset residual atoms may decay.
    dark = states if not case.peak else states[:0]
    if seconds is not None:
        seconds = np.asarray(seconds)
        if (
            seconds.shape != (len(states),)
            or seconds.dtype == np.bool_
            or not np.isfinite(seconds).all()
            or not np.all(seconds[1:] > seconds[:-1])
            or not np.all((seconds >= 0) & (seconds <= 86400))
        ):
            raise ValueError("invalid elapsed clock")
        if case.peak:
            dark = states[seconds <= BOUNDARIES[1]]
        night = states[seconds >= BOUNDARIES[2]][:, [6, 14]]
        if len(night) and np.any(night != night[0]):
            raise ValueError("light extent or dose changed after sunset")
    if np.any(dark[:, [4, 6, 7, 9, 10, 11, 12, 14]]) or (
        not case.thermal and np.any(dark[:, 5])
    ):
        raise ValueError("nonzero dark production")


def _check_inactive(case, states):
    """A masked channel cannot accumulate events, even at roundoff scale."""
    explicit = case.mode != "prompt"
    sinks = MODES[case.mode]
    active = np.array([True, explicit, True, *sinks, case.thermal], dtype=bool)
    if np.any(states[:, 6:14][:, ~active]):
        raise ValueError("inactive channel extent")
    if not explicit and np.any(states[:, 4]):
        raise ValueError("inactive atom inventory")
    if not (sinks[-1] or case.thermal) and np.any(states[:, 5]):
        raise ValueError("inactive nitrate inventory")


def audit(case, states, atol=ATOL, *, seconds=None):
    """Reject invalid accepted states and return extrema in ppb and mol."""
    atol = np.asarray(atol, dtype=float)
    if atol.shape != ATOL.shape or not np.all((atol > 0) & (atol <= ATOL)):
        raise ValueError("invalid absolute tolerances")
    if (
        states.ndim != 2
        or states.shape[1] != 15
        or not np.isfinite(states).all()
    ):
        raise ValueError("invalid accepted state")
    actual = states[:, :6].copy()
    actual[:, 3] += OXYGEN
    floor = -20 - 64 * np.spacing(OXYGEN)
    if np.any(actual < -10 * atol[:6]) or states[:, 3].min() < floor:
        raise ValueError("negative concentration or oxygen floor")
    extents = states[:, 6:14]
    # Include signed dense-output tails. Gross turnover can be much larger
    # than a single ppb, so measure decreasing increments at their own scale.
    slack = 64 * np.spacing(np.maximum(1.0, np.abs(states[:, 6:])))
    if np.any(states[:, 6:] < -slack) or np.any(
        np.diff(states[:, 6:], axis=0) < -slack[1:]
    ):
        raise ValueError("negative or decreasing gross integral")
    _check_inactive(case, states)
    _check_dark(case, states, seconds)
    start = case.initial[:6]
    change = states[:, :6] - start
    expected = extents @ case.net
    _, _, _, loss, _, abstract, store, thermal = extents.T
    nitrogen = np.array([1, 1, 0, 0, 0, 1])
    oxygen = np.array([1, 2, 3, 2, 1, 3])
    mass = nitrogen * 0.014007 + oxygen * 0.015999
    residuals = np.column_stack(
        (
            change - expected,
            change @ nitrogen,
            change @ oxygen,
            change @ mass / mass.min(),
            change[:, 0] + change[:, 1] + store + thermal,
            change[:, 1]
            + change[:, 2]
            + change[:, 4]
            + 2 * (loss + abstract + store + thermal),
            change.sum(axis=1) - change[:, 4] - loss - abstract,
        )
    )
    mol = case.scale * 1e6 * VOLUME_M3 / AVOGADRO_NUMBER
    limit = 1e-9 * start[:2].sum() * mol
    worst = np.max(np.abs(residuals)) * mol
    if not worst <= limit:
        raise ValueError("change budget exceeded")
    # Independently reconstruct the large reservoir with inventory rounding.
    start[3] += OXYGEN
    for weights in (*np.eye(6), nitrogen, oxygen, mass, np.ones(6)):
        unit = mass.min() if weights is mass else 1.0
        initial = start @ weights * mol
        error = (actual @ weights - expected @ weights) * mol - initial
        if not np.all(abs(error) <= limit * unit + 64 * np.spacing(initial)):
            raise ValueError("inventory budget exceeded")
    return dict(
        min_species_ppb=actual.min(axis=0),
        min_extent_ppb=extents.min(axis=0),
        max_residual_mol=worst,
    )


@dataclass(frozen=True)
class Trace:
    """Accepted mesh and requested dense samples, sorted in elapsed seconds."""

    case: Case
    seconds: np.ndarray
    states: np.ndarray
    diagnostics: dict

    @property
    def stored_by_source(self):
        """Terminal NO3 in ppb from association and thermal production."""
        return self.states[:, 12:14]

    @property
    def delta_mol(self):
        """Change in the box gas inventory (mol)."""
        return (
            self.delta_ppb * self.case.scale * 1e6 * VOLUME_M3 / AVOGADRO_NUMBER
        )

    @property
    def pressure_pa(self):
        """Implied pressure (Pa) at fixed T and volume."""
        return DRY[self.case.dry][1] * (1 + self.delta_ppb * 1e-9)

    @property
    def delta_ppb(self):
        """Total gas change in ppb, including the O2 change and fixed N2."""
        return (self.states[:, :6] - self.case.initial[:6]).sum(axis=1)


def integrate(case, samples=(), *, step=300, tighten=1):
    """Integrate the split day with Radau, validating all accepted outputs."""
    samples = np.asarray(samples, dtype=float)
    if (
        samples.ndim != 1
        or not np.all((samples >= 0) & (samples <= 86400))
        or not 0 < step <= 300
        or tighten not in (1, 10)
    ):
        raise ValueError("invalid integration controls")
    state = case.initial
    if not np.all(np.isfinite(state) & (state >= 0)):
        raise ValueError("invalid initial inventory")
    trace = _march(case, samples, state, BOUNDARIES, step, tighten)
    dose = 86400 * case.peak / pi
    if abs(trace.states[-1, -1] - dose) > 1e-12 * dose:
        raise ValueError("photolysis dose mismatch")
    return trace


def _march(case, samples, state, boundaries, step=300, tighten=1):
    """Advance a contiguous prefix or suffix split at every light edge."""
    atol = ATOL / tighten

    def jacobian(time, y):
        return prompt_jacobian(case, time, y)

    times = [np.array([float(boundaries[0])])]
    rows = [state[None, :]]
    for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
        result = solve_ivp(
            lambda time, y: derivative(case, y, case.light(time)),
            (left, right),
            state,
            method="Radau",
            jac=jacobian if case.mode == "prompt" else None,
            dense_output=True,
            max_step=step,
            rtol=2e-9 / tighten,
            atol=atol,
        )
        if not result.success or result.t[-1] != right:
            raise RuntimeError("incomplete Radau interval")
        state = result.y[:, -1]
        times.append(result.t[1:])
        rows.append(result.y[:, 1:].T)
        dense = samples[(samples > left) & (samples < right)]
        dense = np.setdiff1d(dense, result.t)
        if dense.size:
            times.append(dense)
            rows.append(result.sol(dense).T)
    seconds = np.concatenate(times)
    order = seconds.argsort()
    states = np.vstack(rows)[order]
    diagnostics = audit(case, states, atol, seconds=seconds[order])
    return Trace(case, seconds[order], states, diagnostics)
