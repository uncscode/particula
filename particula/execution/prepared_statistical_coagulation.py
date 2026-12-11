"""Prepare and restart the weighted, device-resident coagulation sampler."""

from __future__ import annotations

from numbers import Integral
from threading import RLock

import numpy as np
import warp as wp

from particula import _cpu_batch
from particula.aerosol import Aerosol
from particula.aerosol_validation import validate_aerosol_structure
from particula.box_process import validate_time
from particula.execution import Backend, Device
from particula.execution.gpu_restart import _device_identity, _runtime
from particula.execution.prepared_processes import (
    _get_coagulation_mechanism,
    _plan_coagulation_mechanisms,
    _ProcessPlan,
)
from particula.execution.prepared_types import StatisticalCoagulationCheckpoint
from particula.execution.prepared_updates import forcing_array
from particula.execution.rng import (
    MAX_ROOT_SEED,
    StreamKey,
    _derive_initial_word,
)
from particula.gas import EnvironmentData, GasData
from particula.gpu.kernels.coagulation import CoagulationSubcyclingConfig
from particula.gpu.statistical_coagulation import WarpStatisticalCoagulation


def _get_plan(process):
    """Freeze the native pair law and the weighted sampler's work limits."""
    from particula.dynamics import BrownianCoagulationStrategy, Coagulation

    if type(process) is not Coagulation:
        raise ValueError("restart requires one native Coagulation")
    from particula.dynamics.coagulation.statistical_kernel import (
        validate_statistical_kernel_strategy,
    )

    strategy = process.coagulation_strategy
    validate_statistical_kernel_strategy(strategy)
    plan = _plan_coagulation_mechanisms(strategy)
    controls = tuple(
        (name, getattr(process, "statistical_" + name))
        for name in ("flank_intervals", "max_events", "max_pair_evaluations")
    )
    # Absence of a sampler field is the original full-pair checkpoint format.
    if process.statistical_sampler == "size_first":
        if type(strategy) is not BrownianCoagulationStrategy:
            raise ValueError("size_first requires the built-in Brownian kernel")
        controls += (("sampler", "size_first"),)
    elif process.statistical_sampler != "full_pairs":
        raise ValueError("unknown statistical coagulation sampler")
    return _ProcessPlan(plan.family, plan.parameters + controls)


def _validate_forcing(gas, environment, n_boxes):
    """Check forcing shapes, dtypes and physical bounds before upload."""
    if type(gas) is not GasData or type(environment) is not EnvironmentData:
        raise TypeError("expected native GasData and EnvironmentData")
    if (
        gas.n_boxes != n_boxes
        or environment.n_boxes != n_boxes
        or environment.saturation_ratio.shape != (n_boxes, gas.n_species)
        or gas.concentration.shape != (n_boxes, gas.n_species)
        or gas.molar_mass.shape != (gas.n_species,)
        or gas.partitioning.shape != (gas.n_species,)
        or gas.partitioning.dtype != np.bool_
        or not gas.name
        or not all(type(name) is str and name.strip() for name in gas.name)
        or len(set(gas.name)) != len(gas.name)
    ):
        raise ValueError("inconsistent gas or environment schema")
    for values in (
        gas.concentration,
        gas.molar_mass,
        environment.temperature,
        environment.pressure,
        environment.saturation_ratio,
    ):
        if values.dtype != np.float64 or not np.all(np.isfinite(values)):
            raise ValueError("forcing requires finite float64 arrays")
    if np.any(gas.molar_mass <= 0) or np.any(gas.concentration < 0):
        raise ValueError(
            "gas molar mass must be positive and concentration nonnegative"
        )
    environment.__post_init__()


def _seed_population(particles, root_seed, box_ids):
    """Initialize fresh per-box streams on a detached statistical population.

    Args:
        particles: Native fitted source, including physical box identities.
        root_seed: Unsigned 32-bit seed for this fresh simulation.
        box_ids: Optional unique UTF-8 logical identities in lane order.

    Returns:
        Detached population and unsigned stream keys in physical box order.
        Logical keys survive lane reordering and do not alter physical IDs.
    """
    if (
        isinstance(root_seed, bool)
        or not isinstance(root_seed, Integral)
        or not 0 <= root_seed <= MAX_ROOT_SEED
    ):
        raise ValueError("root_seed must be an unsigned 32-bit integer")
    if box_ids is None:
        box_ids = tuple(str(identifier) for identifier in particles.box_ids)
    if type(box_ids) is not tuple or len(box_ids) != particles.n_boxes:
        raise ValueError("logical_box_ids must have one entry per box")
    words = [
        _derive_initial_word(root_seed, StreamKey(1, "coagulation", identifier))
        for identifier in box_ids
    ]
    if len(set(words)) != len(words):
        raise ValueError("logical box streams must be distinct")
    result = particles.copy()
    for box, word in zip(result.boxes, words, strict=True):
        box.rng[:] = (word, 0)
    return result, np.asarray(words, dtype=np.uint64)


def _get_policy(policy):
    """Require a bounded native subcycling policy or the fixed-step default."""
    if policy is not None and type(policy) is not CoagulationSubcyclingConfig:
        raise TypeError("expected CoagulationSubcyclingConfig")
    return policy


class PreparedStatisticalCoagulation:
    """Advance a collision process on a resident statistical population.

    Construct through Coagulation.prepare(). Pair rates and candidate collisions
    use the selected Warp device. Control scalars synchronize each outer step.
    snapshot() downloads a fitted population, while checkpoint() also saves the
    exact slot order and random counters needed to continue a collision race.
    """

    def __init__(
        self,
        carrier,
        plan,
        gas,
        environment,
        time_step,
        initial_time,
        completed_steps,
        policy,
    ):
        """Bind the sampler to detached forcing and a physical clock."""
        self._lock = RLock()
        self._carrier = carrier
        self._device = Device(Backend.WARP, wp.get_device(carrier.device).alias)
        self._plan = plan
        self._physics = dict(
            mechanism_config=_get_coagulation_mechanism(plan),
            turbulent_dissipation=plan.values.get("turbulent_dissipation", 0.0),
            fluid_density=plan.values.get("fluid_density", 1.2),
            settling_density="mean"
            if plan.values.get("mean_sedimentation_density")
            else 0.0,
        )
        self._policy = policy
        self._gas, self._environment = gas.copy(), environment.copy()
        self._time_step, self._initial_time = time_step, initial_time
        self._completed_steps = completed_steps
        self._diagnostics = None
        if (
            policy
            and carrier.get_workspace_bytes(self._physics["mechanism_config"])
            > policy.max_device_bytes
        ):
            raise OverflowError(
                "statistical coagulation exceeds the subcycling memory ceiling"
            )

    @classmethod
    def prepare(
        cls,
        process,
        aerosol,
        device,
        time_step,
        initial_time,
        root_seed,
        logical_box_ids,
        policy,
        work_config,
        reduction,
    ):
        """Validate and upload a fresh, detached collision population.

        Args:
            process: Native coagulation runnable with its statistical limits.
            aerosol: Initial fitted population, full gas and environment.
            device: Explicit Particula Warp device.
            time_step: Outer interval in seconds, including zero.
            initial_time: Absolute time origin in seconds.
            root_seed: Unsigned seed for fresh streams.
            logical_box_ids: Stable stream identities in physical lane order.
            policy: Optional bounded subcycling configuration.
            work_config: Ordinary resolved work policy, incompatible here.
            reduction: Condensation reduction setting; must be auto.

        Returns:
            An owner with detached forcing and resident collision cohorts.
        """
        if work_config is not None:
            raise ValueError(
                "set the statistical event and pair limits "
                "on Coagulation for the weighted sampler"
            )
        if reduction != "auto":
            raise ValueError("condensation reduction requires condensation")
        validate_aerosol_structure(
            aerosol.particles, aerosol.gas, aerosol.environment
        )
        aerosol.particles.validate_representation()
        if aerosol.fields.specs:
            raise ValueError(
                "statistical coagulation has no extension-field collision law"
            )
        _validate_forcing(
            aerosol.gas, aerosol.environment, aerosol.particles.n_boxes
        )
        plan = _get_plan(process)
        policy = _get_policy(policy)
        controls = {
            name: plan.values[name]
            for name in (
                "flank_intervals",
                "max_events",
                "max_pair_evaluations",
            )
        }
        if policy:
            controls["max_workspace_bytes"] = policy.max_device_bytes
        particles, stream_keys = _seed_population(
            aerosol.particles, root_seed, logical_box_ids
        )
        carrier = WarpStatisticalCoagulation(
            particles,
            sampler=plan.values.get("sampler", "full_pairs"),
            stream_keys=stream_keys,
            device=device.native,
            **controls,
        )
        return cls(
            carrier,
            plan,
            aerosol.gas,
            aerosol.environment,
            time_step,
            initial_time,
            0,
            policy,
        )

    @property
    def device(self):
        """Return the explicit Warp target."""
        return self._device

    @property
    def time_step(self):
        """Return the duration of a complete step [s]."""
        return self._time_step

    @property
    def completed_steps(self):
        """Return the number of committed outer steps."""
        return self._completed_steps

    @property
    def simulated_time(self):
        """Return the elapsed time covered by committed steps [s]."""
        return self._completed_steps * self._time_step

    @property
    def current_time(self):
        """Return absolute time at the last committed step [s]."""
        return self._initial_time + self.simulated_time

    @property
    def closed(self):
        """Return whether the device sampler has been released."""
        return self._carrier is None

    @property
    def gas_names(self):
        """Return gas species names in concentration-array order."""
        return tuple(self._gas.name)

    def _require_active(self):
        """Reject access after the resident sampler has been released."""
        if self.closed:
            raise RuntimeError("prepared statistical coagulation is closed")

    def step(self):
        """Commit one outer step across all boxes and adaptive passes.

        Subdivision uses the largest proposal rate across boxes and targets
        half the applicable work limits in expectation. A realized overflow or
        exhausted policy discards the outer candidate, including its RNG draws.
        """
        with self._lock:
            self._require_active()
            validate_time(
                self._initial_time + (self.completed_steps + 1) * self.time_step
            )
            forcing = (
                self._environment.temperature,
                self._environment.pressure,
            )
            policy = self._policy
            durations = []
            if self.time_step == 0:
                events = np.zeros(self._carrier.n_boxes, dtype=np.int64)
                durations.append(0.0)
            elif policy is None:
                self._carrier.step(*forcing, self.time_step, **self._physics)
                events = self._carrier.last_events.copy()
                durations.append(self.time_step)
            else:
                candidate = self._carrier.copy()
                events = np.zeros(candidate.n_boxes, dtype=np.int64)
                remaining = self.time_step
                budget = self._plan.values["max_events"] / 2
                if self._plan.values.get("sampler") == "size_first":
                    # Every accepted collision needs one proposal. Bound both
                    # the candidate work and the number of new daughters.
                    budget = min(
                        budget, self._plan.values["max_pair_evaluations"] / 2
                    )
                for _ in range(policy.max_subcycles):
                    rates = candidate.proposal_rate(*forcing, **self._physics)
                    rate = float(np.max(rates))
                    if not np.isfinite(rate) or rate < 0:
                        raise ValueError(
                            "invalid statistical collision propensity"
                        )
                    duration = remaining
                    while rate * duration > budget:
                        duration *= 0.5
                        if duration < policy.min_substep:
                            raise OverflowError(
                                "minimum coagulation substep exhausted"
                            )
                    candidate.step(*forcing, duration, **self._physics)
                    events += candidate.last_events
                    durations.append(duration)
                    remaining -= duration
                    if remaining == 0:
                        break
                else:
                    raise OverflowError(
                        "maximum statistical coagulation subcycles exhausted"
                    )
                self._carrier = candidate
            self._completed_steps += 1
            self._diagnostics = (events, tuple(durations))

    def run(self, steps):
        """Advance a nonnegative integer number of complete steps."""
        if (
            isinstance(steps, bool)
            or not isinstance(steps, Integral)
            or steps < 0
        ):
            raise ValueError("steps must be a nonnegative integer")
        with self._lock:
            self._require_active()
            for _ in range(steps):
                self.step()

    def coagulation_diagnostics(self):
        """Return per-box events and accepted durations [s] for the last step.

        A newly prepared or resumed owner has no local step history.
        Values cover the full outer step, including all accepted subcycles.
        """
        with self._lock:
            self._require_active()
            if self._diagnostics is None:
                return None
            events, durations = self._diagnostics
            return {"events": events.copy(), "substep_sizes": durations}

    def synchronize(self):
        """Wait for the selected Warp device at an observation boundary."""
        with self._lock:
            self._require_active()
            wp.synchronize_device(self.device.native)

    def snapshot(self):
        """Download a detached population, gas and environment."""
        with self._lock:
            self._require_active()
            return Aerosol(
                particles=self._carrier.to_cpu(),
                gas=self._gas.copy(),
                environment=self._environment.copy(),
            )

    def update_environment(
        self, *, temperature=None, pressure=None, saturation_ratio=None
    ):
        """Set temperature [K], pressure [Pa] or saturation ratio [1]."""
        with self._lock:
            self._require_active()
            candidate = self._environment.copy()
            if all(
                value is None
                for value in (temperature, pressure, saturation_ratio)
            ):
                raise ValueError("supply at least one environment field")
            for name, value in (
                ("temperature", temperature),
                ("pressure", pressure),
                ("saturation_ratio", saturation_ratio),
            ):
                if value is not None:
                    array = getattr(candidate, name)
                    array[:] = forcing_array(
                        value,
                        array.shape,
                        name,
                        positive=name != "saturation_ratio",
                    )
            self._environment = candidate

    def update_gas(self, concentration):
        """Set detached full-gas concentrations [kg/m³] in gas_names order."""
        with self._lock:
            self._require_active()
            array = self._gas.concentration
            array[:] = forcing_array(
                concentration, array.shape, "concentration", positive=False
            )

    def checkpoint(self):
        """Download exact ledger arrays at a committed step for restart."""
        with self._lock:
            self._require_active()
            policy = self._policy
            return StatisticalCoagulationCheckpoint(
                1,
                _runtime(),
                _device_identity(wp.get_device(self.device.native)),
                self._plan,
                tuple(sorted(self._carrier.checkpoint_state().items())),
                self._gas.copy(),
                self._environment.copy(),
                self._initial_time,
                self.time_step,
                self.completed_steps,
                None
                if policy is None
                else (
                    policy.min_substep,
                    policy.max_subcycles,
                    policy.max_device_bytes,
                ),
            )

    def close(self):
        """Release the owned device arrays without downloading a snapshot."""
        with self._lock:
            self._carrier = None

    def __enter__(self):
        """Return the open owner for a bounded simulation scope."""
        self._require_active()
        return self

    def __exit__(self, *_exc):
        """Release the resident sampler at scope exit."""
        self.close()


def validate_checkpoint(saved):
    """Validate statistical restart metadata and arrays on the host.

    Args:
        saved: Exact checkpoint of a committed statistical collision step.

    Returns:
        Validated cohort arrays and optional subcycling policy. Exact device
        identity and current runnable compatibility are tested at resume.
    """
    if (
        type(saved) is not StatisticalCoagulationCheckpoint
        or type(saved.schema_version) is not int
        or saved.schema_version != 1
        or saved.runtime != _runtime()
    ):
        raise ValueError("incompatible statistical coagulation restart")
    if (
        type(saved.device) is not tuple
        or len(saved.device) != 5
        or type(saved.device[0]) is not str
        or type(saved.process) is not _ProcessPlan
        or saved.process.family != "coagulation"
    ):
        raise ValueError("malformed statistical device or process signature")
    if type(saved.completed_steps) is not int or saved.completed_steps < 0:
        raise ValueError("invalid statistical restart step count")
    dt = _cpu_batch.duration(saved.time_step, 1)
    validate_time(
        validate_time(saved.initial_time) + saved.completed_steps * dt
    )
    policy = (
        None
        if saved.subcycling is None
        else CoagulationSubcyclingConfig(*saved.subcycling)
    )
    state = dict(saved.state)
    if len(state) != len(saved.state):
        raise ValueError("duplicate statistical checkpoint array name")
    limits = (
        {}
        if policy is None
        else {"max_workspace_bytes": policy.max_device_bytes}
    )
    n_boxes = WarpStatisticalCoagulation.validate_checkpoint_state(
        state, **limits
    )
    # The outer clock uses multiplication; the ledger adds accepted passes.
    # Bound the rounding difference by their maximum number of additions.
    additions = saved.completed_steps * (policy.max_subcycles if policy else 1)
    tolerance = min(1e-7, (additions + 1) * np.finfo(float).eps)
    if not np.isclose(
        state["elapsed"].item(),
        saved.completed_steps * dt,
        rtol=tolerance,
        atol=0.0,
    ):
        raise ValueError("statistical ledger and outer clock disagree")
    _validate_forcing(saved.gas, saved.environment, n_boxes)
    options = state["options"]
    sampler = "size_first" if len(options) == 5 else "full_pairs"
    if sampler != saved.process.values.get("sampler", "full_pairs"):
        raise ValueError("inconsistent statistical sampler in checkpoint")
    if policy is not None and options[3] != policy.max_device_bytes:
        raise ValueError("inconsistent statistical memory ceiling")
    names = ("flank_intervals", "max_events", "max_pair_evaluations")
    if tuple(options[:3]) != tuple(
        saved.process.values[name] for name in names
    ):
        raise ValueError("inconsistent statistical sampler controls")
    return state, policy


def resume_statistical_coagulation(
    processes, saved, backend, device, registry, retry_subcycling
):
    """Restore the exact ledger, random counters, pair law and clock."""
    if (
        backend is not Backend.WARP
        or registry is not None
        or len(processes) != 1
        or _get_plan(processes[0]) != saved.process
    ):
        raise ValueError(
            "statistical restart requires the original process configuration"
        )
    state, policy = validate_checkpoint(saved)
    target = wp.get_device(saved.device[0] if device is None else device)
    if _device_identity(target) != saved.device:
        raise ValueError(
            "statistical restart requires the exact checkpoint device"
        )
    if retry_subcycling is not None:
        retry = _get_policy(retry_subcycling)
        if (
            policy is None
            or retry.min_substep > policy.min_substep
            or retry.max_subcycles < policy.max_subcycles
            or retry.max_device_bytes < policy.max_device_bytes
        ):
            raise ValueError("retry may only relax a saved adaptive policy")
        # Only the explicitly relaxed control changes. Keep the checkpoint
        # owned by the caller and all continuation arrays intact.
        state = dict(state)
        options = state["options"].copy()
        options[3] = retry.max_device_bytes
        state["options"] = options
        policy = retry
    limits = (
        {}
        if policy is None
        else {"max_workspace_bytes": policy.max_device_bytes}
    )
    carrier = WarpStatisticalCoagulation.from_checkpoint_state(
        state, device=target.alias, **limits
    )
    return PreparedStatisticalCoagulation(
        carrier,
        saved.process,
        saved.gas,
        saved.environment,
        saved.time_step,
        saved.initial_time,
        saved.completed_steps,
        policy,
    )
