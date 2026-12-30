"""Propagate physical and instrument uncertainty in simulated campaigns."""

from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from particula import _cpu_batch
from particula.aerosol import Aerosol
from particula.citations._collection import _current, mark, successful
from particula.experimental_design.prediction import predict
from particula.experimental_design.signals import Signals, covariance_factor
from particula.particles.statistical_particle_data import (
    StatisticalParticleData,
)


def _identity(value, key):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Integral)
        or value < 0
    ):
        raise ValueError(f"{key} must be a nonnegative integer")
    return int(value)


def _stream(seed, *ids):
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=ids))


def _vector(value, width, default):
    if value is None:
        return np.full(width, default)
    out = np.array(value, dtype=float, copy=True)
    if (
        out.shape != (width,)
        or not (
            np.isfinite(out) | ((default == -np.inf) & np.isneginf(out))
        ).all()
    ):
        raise ValueError("Supply one valid setting per declared channel")
    return out


class InstrumentUncertainty:
    """Model a named set of channels in the units of their predictions.

    Covariances are additive, in products of channel units. Reading errors
    vary per exposure, run offsets are shared across its exposures, and
    campaign offsets persist across runs with the same campaign identity.
    campaign_gain_cov is fractional gain covariance applied before counting.
    counts_per_unit converts signals to expected counts, per channel or per
    exposure and channel. Zero disables counting for that entry.
    resolution is the rounding increment in output units (zero disables).
    detection_limit censors values strictly below threshold after digitization.
    """

    def __init__(
        self,
        names,
        *,
        reading_cov=None,
        run_cov=None,
        campaign_cov=None,
        campaign_gain_cov=None,
        counts_per_unit=None,
        resolution=None,
        detection_limit=None,
    ):
        """Validate and factor the covariances once per instrument design."""
        self.names = tuple(names)
        if (
            not self.names
            or len(set(self.names)) != len(self.names)
            or any(not isinstance(n, str) or not n.strip() for n in self.names)
        ):
            raise ValueError("Supply unique channel names")
        self._factors = tuple(
            covariance_factor(cov, len(self.names))
            for cov in (campaign_cov, run_cov, reading_cov)
        )
        self._gain = covariance_factor(campaign_gain_cov, len(self.names))
        self._counts = self._count_factors(counts_per_unit)
        self._resolution = _vector(resolution, len(self.names), 0.0)
        self._limit = _vector(detection_limit, len(self.names), -np.inf)
        if (self._counts < 0).any() or (self._resolution < 0).any():
            raise ValueError(
                "Counting factors and resolution must be nonnegative"
            )

    def _count_factors(self, factors):
        if factors is None:
            return np.zeros(len(self.names))
        out = np.array(factors, dtype=float, copy=True)
        if (
            out.ndim not in (1, 2)
            or out.shape[-1] != len(self.names)
            or not np.isfinite(out).all()
        ):
            raise ValueError(
                "Counting factors must match channels or time by channel"
            )
        return out

    def observe(self, expected, *, seed, campaign_id=0, run_id=0):
        """Draw a run independently of batch size and traversal order."""
        seed = _identity(seed, "seed")
        campaign_id = _identity(campaign_id, "campaign_id")
        run_id = _identity(run_id, "run_id")
        if set(expected.names) != set(self.names):
            raise ValueError("Prediction and uncertainty channel names differ")
        order = [expected.names.index(n) for n in self.names]
        readings = expected.values[:, order].copy()
        if not np.isfinite(readings).all():
            raise ValueError("Expected signals must be finite")
        campaign, run, reading = self._factors
        shared = _stream(seed, 0, campaign_id)
        local = _stream(seed, 1, campaign_id, run_id)
        sample = _stream(seed, 2, campaign_id, run_id)
        gain = self._gain @ _stream(seed, 5, campaign_id).normal(
            size=len(order)
        )
        readings *= 1 + gain
        factors = np.broadcast_to(self._counts, readings.shape)
        counts = factors > 0
        if counts.any():
            means = readings[counts] * factors[counts]
            if np.any(means < 0):
                raise ValueError("Poisson channels require nonnegative signals")
            readings[counts] = sample.poisson(means) / factors[counts]
        readings += campaign @ shared.normal(size=len(order))
        readings += run @ local.normal(size=len(order))
        readings += sample.normal(size=readings.shape) @ reading.T
        steps = self._resolution > 0
        readings[:, steps] = (
            np.rint(readings[:, steps] / self._resolution[steps])
            * self._resolution[steps]
        )
        censored = readings < self._limit
        readings[censored] = np.nan
        inverse = np.argsort(order)
        mask = censored[:, inverse]
        mask.setflags(write=False)
        result = SimulatedExperiment(
            expected,
            Signals(
                expected.schedule,
                expected.names,
                expected.units,
                readings[:, inverse],
            ),
            mask,
            campaign_id,
            run_id,
        )
        if _current() is not None:
            if any(np.any(f) for f in (*self._factors, self._gain)):
                mark("design.streams")
                mark("design.noise")
            if counts.any():
                mark("design.streams")
                mark("design.counts")
            if steps.any():
                mark("design.rounding")
            if np.isfinite(self._limit).any():
                mark("design.censoring")
        return result


@dataclass(frozen=True)
class SimulatedExperiment:
    """Pair the noiseless forecast with measured values and detection flags."""

    expected: Signals
    observed: Signals
    censored: np.ndarray
    campaign_id: int
    run_id: int


@successful("design.streams")
def simulate_experiment(
    state,
    process,
    schedule,
    responses,
    instrument,
    *,
    time_step,
    seed,
    campaign_id=0,
    run_id=0,
    realize=None,
    device="numpy",
):
    """Simulate a single independent run within a reproducible campaign.

    realize(detached_state, detached_process, rng) returns a state/process pair,
    for example after drawing initial size and a kinetic coefficient. Each run
    has separate streams for these inputs, process dynamics, and instrument
    noise. Repeating (seed, campaign_id, run_id) replays it in any batch order.

    On NumPy, a fresh run starts statistical particle draws at counter zero
    on a detached copy of the realized state. Direct NumPy predict calls
    retain the supplied particle streams. Use CPUSimulation.resume for exact
    continuation of a checkpoint.
    """
    seed = _identity(seed, "seed")
    campaign_id = _identity(campaign_id, "campaign_id")
    run_id = _identity(run_id, "run_id")
    if realize is not None:
        state, process = realize(
            _cpu_batch.detached(state),
            deepcopy(process),
            _stream(seed, 3, campaign_id, run_id),
        )
    physics_seed = int(_stream(seed, 4, campaign_id, run_id).integers(0, 2**31))
    # Detachment constructs a native Aerosol. Leave unsupported carriers
    # intact for the CPU owner's exact-type validation.
    if (
        device == "numpy"
        and type(state) is Aerosol
        and isinstance(state.particles, StatisticalParticleData)
    ):
        # Particle samplers combine their own root with the physical box ID.
        # Even a custom realization can return a caller-owned population.
        state = _cpu_batch.detached(state)
        particle_seed = _stream(seed, 6, campaign_id, run_id).integers(
            0, 2**64, dtype=np.uint64
        )
        for box in state.particles.boxes:
            box.rng[:] = (particle_seed, 0)
    expected = predict(
        state,
        process,
        schedule,
        responses,
        time_step=time_step,
        device=device,
        seed=physics_seed,
    )
    return instrument.observe(
        expected, seed=seed, campaign_id=campaign_id, run_id=run_id
    )
