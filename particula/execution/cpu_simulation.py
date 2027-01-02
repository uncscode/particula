"""Native NumPy fixed-step ownership, observation and exact CPU continuation.

This owner executes native CPU runnables with CPUExecutionContext, never Warp
CPU. Each complete cycle stages state, process diagnostics and RNG together.
Restart compares signatures of explicitly supported native configurations.
It does not infer custom code identity or impose GPU capability restrictions.
"""

from collections.abc import Callable
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from functools import wraps
from hashlib import sha256

import numpy as np

from particula import _cpu_batch
from particula.aerosol import Aerosol
from particula.citations import Report
from particula.citations._collection import _current, mark, note_gap, suppress
from particula.execution._cpu_citations import AcceptedEvidence
from particula.execution._nucleation_saturation import (
    nucleation_provider,
    refresh_saturation,
)
from particula.execution.cpu_configuration import cpu_process_identity
from particula.execution.cpu_context import CPUExecutionContext
from particula.execution.statistical_coupling import StatisticalCoupling
from particula.gas import EnvironmentData, GasData
from particula.particles.bulk_particle_data import BulkLayout, BulkParticleData
from particula.particles.statistical_particle_data import (
    StatisticalParticleData,
)
from particula.runnable import (
    RunnableSequence,
    _cycle_options,
    _gas_budget,
    _preflight_bulk_sequence,
)


def _bulk_digest(volume, dry_air_mass, values):
    """Bind equal-shaped vectors to their positions across disk and memory."""
    digest = sha256()
    for vector in (volume, dry_air_mass, *values):
        digest.update(vector.tobytes())
    return digest.digest()


@dataclass(frozen=True, slots=True)
class _BulkMoments:
    """Store geometry and one per-kg-dry-air vector per ordered layout key."""

    layout: BulkLayout
    volume: np.ndarray
    dry_air_mass: np.ndarray
    values: tuple[np.ndarray, ...]
    digest: bytes

    @classmethod
    def pack(cls, particles):
        """Take ownership of an already detached bulk population."""
        volume, dry = particles.volume, particles.dry_air_mass
        values = tuple(particles.values[s.key] for s in particles.layout.fields)
        return cls(
            particles.layout,
            volume,
            dry,
            values,
            _bulk_digest(volume, dry, values),
        )

    def unpack(self):
        """Check order and storage before constructing the keyed population."""
        if type(self.layout) is not BulkLayout:
            raise ValueError("expected a bulk layout")
        self.layout.__post_init__()
        keys = tuple(spec.key for spec in self.layout.fields)
        if type(self.values) is not tuple or len(self.values) != len(keys):
            raise ValueError("bulk moment count differs from layout")
        for vector in (self.volume, self.dry_air_mass, *self.values):
            if (
                type(vector) is not np.ndarray
                or vector.dtype != np.float64
                or vector.ndim != 1
                or vector.shape != self.volume.shape
            ):
                raise ValueError("invalid bulk checkpoint vector")
        if type(self.digest) is not bytes or self.digest != _bulk_digest(
            self.volume, self.dry_air_mass, self.values
        ):
            raise ValueError("bulk checkpoint vector order or data differs")
        return BulkParticleData(
            self.layout,
            self.volume,
            self.dry_air_mass,
            dict(zip(keys, self.values, strict=True)),
        )


def _bulk_layout(state):
    """Return the accepted layout for a bulk cycle, or the native default."""
    particles = getattr(state, "particles", None)
    return particles.layout if isinstance(particles, BulkParticleData) else None


def pack_native(state):
    """Detach native carriers, auxiliary field schemas, values and budgets."""
    copy = _cpu_batch.detached(state)
    return (
        _BulkMoments.pack(copy.particles)
        if isinstance(copy.particles, BulkParticleData)
        else copy.particles,
        copy.gas,
        copy.environment,
        tuple(
            (spec, copy.fields[spec.name].copy())
            for spec in copy.fields.specs.values()
        ),
        tuple(
            (name, value.copy())
            for name, value in copy.fields.transaction_arrays()
        ),
    )


def unpack_native(saved, *, bulk=False):
    """Validate and reconstruct native fields with explicit names and shapes."""
    particles, gas, environment, fields, ledgers = saved
    if bulk:
        if (
            type(saved) is not tuple
            or type(particles) is not _BulkMoments
            or type(gas) is not GasData
            or type(environment) is not EnvironmentData
            or type(fields) is not tuple
            or type(ledgers) is not tuple
            or ledgers != ()
            or any(
                type(entry) is not tuple
                or len(entry) != 2
                or type(entry[1]) is not np.ndarray
                for entry in fields
            )
        ):
            raise ValueError("invalid bulk CPU checkpoint state")
        particles = particles.unpack()
    elif isinstance(particles, _BulkMoments):
        raise ValueError("bulk state requires CPU checkpoint schema 4")
    else:
        particles = particles.copy()
    result = Aerosol(
        particles=particles,
        gas=gas.copy(),
        environment=environment.copy(),
    )
    for spec, values in fields:
        result.fields.add(spec, values)
    targets = dict(result.fields.transaction_arrays())
    supplied = dict(ledgers)
    if len(supplied) != len(ledgers) or set(supplied) != set(targets):
        raise ValueError("CPU restart field inventory schema differs")
    for name, value in supplied.items():
        target = targets[name]
        if (
            value.shape != target.shape
            or value.dtype != target.dtype
            or not np.all(np.isfinite(value))
        ):
            raise ValueError("CPU restart field inventory payload differs")
        target[:] = value
    _cpu_batch.validate(result, bulk_layout=particles.layout if bulk else None)
    return result


@dataclass(frozen=True)
class CPUCheckpoint:
    """Retain accepted carriers and canonical CPU random continuation.

    Schema 2 stores ordinary particles, 3 stores statistical coupling and
    4 stores ordered bulk moments. Each requires matching process identities.
    """

    schema_version: int
    state: tuple
    processes: tuple
    time: float
    time_step: float
    completed_steps: int
    root_seed: int
    box_ids: tuple[str, ...]
    rng: bytes
    auxiliary: tuple


_claim_restart: ContextVar[Callable | None] = ContextVar(
    "cpu_statistical_restart", default=None
)


def _bind_restart(initialize):
    """Bind at the outer initializer, before it can create nested owners."""

    @wraps(initialize)
    def wrapped(self, /, *args, **kwargs):
        claim = _claim_restart.get()
        if claim is not None:
            claim(self, *args, **kwargs)
        return initialize(self, *args, **kwargs)

    # Check identity because functools.wraps can copy the marker to a new
    # initializer that also needs to bind before it calls super().
    wrapped._cpu_restart_binding = wrapped
    return wrapped


def _resume_statistical(cls, state, process, options):
    """Restore exactly one owner through the normal constructor."""
    expected = (id(state), id(process), id(options["statistical_coupling"]))
    candidate = None

    def claim(owner, /, aerosol=None, process=None, *args, **kwargs):
        nonlocal candidate
        supplied = (
            id(aerosol),
            id(process),
            id(kwargs.get("statistical_coupling")),
        )
        if type(owner) is not cls or supplied != expected:
            return
        # A copied context cannot consume the originating context's token.
        try:
            _claim_restart.reset(token)
        except (ValueError, RuntimeError):
            return
        candidate = owner
        owner.__dict__["_restart_inputs"] = expected

    token = _claim_restart.set(claim)
    try:
        result = cls(state, process, **options)
        if candidate is not None and result is not candidate:
            raise ValueError(
                "statistical restart must return the initialized owner"
            )
        if candidate is not None and "_restart_inputs" in candidate.__dict__:
            raise ValueError(
                "statistical restart requires CPUSimulation.__init__"
            )
        candidate = None
        return result
    finally:
        if _claim_restart.get() is claim:
            _claim_restart.reset(token)
        if candidate is not None:
            # A factory may fail before or after forwarding to the base.
            candidate.__dict__.pop("_restart_inputs", None)
            candidate.__dict__.pop("_state", None)
            candidate = None


class CPUSimulation:
    """Own a detached CPU simulation with explicit duration and RNG identity.

    Supported built-in configuration is compiled for identity only; numerical
    execution always calls native CPU runnables. snapshot() is detached. Output
    times may shorten cycles; exact continuation assumes the same subsequent
    schedule and forcing. Native arrays/configuration supplied by the caller
    may subsequently change without mutating this owner.
    """

    def __init_subclass__(cls, **kwargs):
        """Recognize the receiving owner even with a custom allocator."""
        super().__init_subclass__(**kwargs)
        # A cooperative mixin may run before CPUSimulation.__init__.
        initialize = cls.__init__
        if getattr(initialize, "_cpu_restart_binding", None) is not initialize:
            cls.__init__ = _bind_restart(initialize)

    @_bind_restart
    def __init__(
        self,
        aerosol,
        process,
        *,
        time_step,
        time=0.0,
        root_seed=0,
        box_ids=None,
        statistical_coupling=None,
        capture_citations=False,
    ):
        """Validate built-in processes and detach state/configuration.

        Args:
            capture_citations: Track accepted cycles for offline reports.
            aerosol: Native CPU aerosol at the initial boundary.
            process: Native runnable or ordered sequence.
            time_step: Maximum duration per accepted cycle in seconds.
            time: Initial absolute time in seconds.
            root_seed: Root of the CPU execution context streams. Statistical
                particle samplers retain their own checkpointed counters.
            box_ids: Context stream names in storage order. Statistical boxes
                default to the string forms of their physical IDs.
            statistical_coupling: Optional StatisticalCoupling for a fitted
                population. Ion kinetics precede end-of-cycle exchange.
        """
        self._coupling = None
        resuming = self.__dict__.pop("_restart_inputs", None) == (
            id(aerosol),
            id(process),
            id(statistical_coupling),
        )
        if isinstance(
            getattr(aerosol, "particles", None), StatisticalParticleData
        ):
            if statistical_coupling is None:
                statistical_coupling = StatisticalCoupling()
            if type(statistical_coupling) is not StatisticalCoupling:
                raise TypeError("expected StatisticalCoupling")
            self._coupling = deepcopy(statistical_coupling)
            if box_ids is None:
                box_ids = tuple(map(str, aerosol.particles.box_ids))
        else:
            if statistical_coupling is not None:
                raise TypeError(
                    "statistical coupling requires statistical particles"
                )
            _cpu_batch.validate(aerosol, bulk_layout=_bulk_layout(aerosol))
        leaves = (
            tuple(process._leaf_processes())
            if isinstance(process, RunnableSequence)
            else (process,)
        )
        self._plans = tuple(
            cpu_process_identity(p, particles=aerosol.particles) for p in leaves
        )
        if not leaves or any(not hasattr(p, "_namespace") for p in leaves):
            raise ValueError(
                "CPU restart profile requires native built-in runnables"
            )
        self._time = _cpu_batch.duration(time, 1)
        _gas_budget(leaves, aerosol, self._time)
        if self._coupling is not None:
            self._coupling.validate(
                aerosol, leaves, time_step, resuming=resuming
            )
            self._plans += (self._coupling.identity(aerosol.particles),)
        else:
            nucleation_provider(leaves)
        self.time_step = _cpu_batch.duration(time_step, 1)
        if self.time_step <= 0:
            raise ValueError("time_step must be positive")
        ids = (
            tuple(str(i) for i in range(aerosol.particles.n_boxes))
            if box_ids is None
            else box_ids
        )
        self._context = CPUExecutionContext(root_seed, ids)
        self._context._begin(aerosol.particles.n_boxes)
        if _bulk_layout(aerosol) is not None:
            _preflight_bulk_sequence(leaves, aerosol, self._context)
        self._processes = deepcopy(leaves)
        self._state = _cpu_batch.detached(aerosol)
        self.completed_steps = 0
        self._citations = AcceptedEvidence() if capture_citations else None

    @property
    def time(self):
        """Return accepted absolute time [s]."""
        return self._time

    def step(self, bound):
        """Accept a complete CPU cycle; retain state/RNG/clock on failure."""
        if _current() is not None:
            # Unknown scientific descendants cannot leak evidence to callers.
            before = self.time
            with suppress():
                after = self._step(bound)
            if after > before:
                mark("particula")
                note_gap(
                    "CPUSimulation reports methods for accepted cycles "
                    "separately. Set capture_citations=True at construction "
                    "and read "
                    'simulation.cite(mode="observed") after stepping.'
                )
            return after
        return self._step(bound)

    def cite(self, *, mode: str = "configured") -> Report:
        """Return a frozen bibliography for this native CPU simulation.

        Args:
            mode: "configured" inspects the retained process configuration,
                including conditional candidates and coverage gaps. "observed"
                reports the accepted history collected with capture_citations.

        Returns:
            A configuration-derived candidate bibliography or observed report.

        Raises:
            RuntimeError: Observed capture was disabled on this owner.
            ValueError: The requested mode is unknown.
        """
        if mode == "configured":
            from particula.execution._cpu_preview import configuration_report

            return configuration_report(self._processes, self._coupling)
        if mode != "observed":
            raise ValueError("Citation mode must be 'configured' or 'observed'")
        if self._citations is None:
            raise RuntimeError("Create the owner with capture_citations=True")
        return self._citations.report(self.completed_steps, self.time)

    def _step(self, bound):
        bound = _cpu_batch.duration(bound, 1)
        if bound < self.time:
            raise ValueError("bound precedes accepted time")
        if bound == self.time:
            return self.time
        duration = min(self.time_step, bound - self.time)
        if self.time + duration == self.time:
            raise RuntimeError("cycle cannot advance floating-point time")
        stop = bound if duration == bound - self.time else self.time + duration
        evidence = self._citations
        stage = ({"particula"}, set()) if evidence is not None else None
        candidate = _cpu_batch.detached(self._state)
        context = deepcopy(self._context)
        processes = deepcopy(self._processes)
        if self._coupling is not None:
            self._coupling = self._coupling.advance(
                candidate, processes, context, duration, self.time
            )
            if stage is not None:
                stage[1].add(
                    "StatisticalCoupling and cache reuse are unqualified"
                )
        else:
            self._advance_native(
                candidate, context, processes, duration, stop, stage
            )
        self._state, self._context, self._processes = (
            candidate,
            context,
            processes,
        )
        self._time = stop
        self.completed_steps += 1
        if stage is not None:
            evidence.accept(stage)
        return self.time

    def _advance_native(
        self, candidate, context, processes, duration, stop, stage
    ):
        layout = _bulk_layout(self._state)
        if layout is not None:
            _preflight_bulk_sequence(processes, candidate, context)
        owner = _gas_budget(processes, candidate, self.time)
        if owner is not None:
            owner._budget.check_time(stop)
            duration = stop - self.time
        provider = nucleation_provider(processes)
        for process in processes:
            refresh_saturation(candidate, provider, process)
            execute = process.execute
            scope = (
                AcceptedEvidence.record_process(
                    process, execute, *stage, self._citations.uses
                )
                if stage is not None
                else None
            )
            options = _cycle_options(process, owner, self.time, stop)
            if scope is None:
                result = execute(
                    candidate, duration, context=context, **options
                )
            else:
                with scope:
                    result = execute(
                        candidate, duration, context=context, **options
                    )
                stage[0].update(scope.uses)
                stage[1].update(scope.gaps)
            if owner is not None:
                owner._budget.check(candidate)
            if result is not candidate:
                raise ValueError(
                    "CPU process replaced native state unexpectedly"
                )
        refresh_saturation(candidate, provider)
        _cpu_batch.validate(candidate, bulk_layout=layout)
        if owner is not None:
            owner._budget.validate_boundary(owner, candidate, stop)

    def update_statistical_forcing(
        self,
        *,
        temperature=None,
        pressure=None,
        saturation_ratio=None,
        concentration=None,
    ):
        """Replace statistical box forcing atomically between CPU cycles.

        After an accepted cycle, omit concentration to retain the gas.
        As on restart, a source checks its precursor interval at evaluation
        if an earlier process can change that gas. An explicit concentration
        is checked immediately, even if it matches the accepted value.

        Args:
            temperature: Scalar or per-box absolute temperature in K.
            pressure: Scalar or per-box pressure in Pa.
            saturation_ratio: Values broadcast to (boxes, gas species).
            concentration: Full-gas concentrations in kg/m³ in native order.

        Raises:
            ValueError: Missing, invalid or unsupported forcing. No fields
                are published when a coupled process rejects the update.
        """
        from particula.execution.prepared_updates import forcing_array

        if self._coupling is None:
            raise ValueError("requires a statistical CPU simulation")
        if all(
            value is None
            for value in (
                temperature,
                pressure,
                saturation_ratio,
                concentration,
            )
        ):
            raise ValueError("supply at least one forcing field")
        provider = nucleation_provider(self._processes)
        if provider is not None and saturation_ratio is not None:
            raise ValueError("condensation owns derived saturation_ratio")
        candidate = _cpu_batch.detached(self._state)
        for target, value, name, positive in (
            (
                candidate.environment.temperature,
                temperature,
                "temperature",
                True,
            ),
            (candidate.environment.pressure, pressure, "pressure", True),
            (
                candidate.environment.saturation_ratio,
                saturation_ratio,
                "saturation_ratio",
                False,
            ),
            (
                candidate.gas.concentration,
                concentration,
                "concentration",
                False,
            ),
        ):
            if value is not None:
                target[:] = forcing_array(
                    value, target.shape, name, positive=positive
                )
        refresh_saturation(candidate, provider)
        self._coupling.validate(
            candidate,
            self._processes,
            self.time_step,
            resuming=self.completed_steps > 0 and concentration is None,
        )
        self._state = candidate

    @property
    def ion_inventory(self):
        """Return detached free and neutral counts, or None without pools."""
        return (
            deepcopy(self._coupling.ions)
            if self._coupling is not None
            else None
        )

    def snapshot(self):
        """Return detached native accepted state with auxiliary fields."""
        return _cpu_batch.detached(self._state)

    def checkpoint(self):
        """Detach native state and RNG bytes between accepted cycles."""
        if self._coupling is not None:
            version, state = 3, self._coupling.pack(self._state)
        else:
            version = 4 if _bulk_layout(self._state) is not None else 2
            state = pack_native(self._state)
        return CPUCheckpoint(
            version,
            state,
            self._plans,
            self.time,
            self.time_step,
            self.completed_steps,
            self._context.root_seed,
            self._context.box_ids,
            self._context._checkpoint(),
            self._auxiliary(),
        )

    def _auxiliary(self):
        """Detach last-step latent energy as a diagnostic."""
        return tuple(
            (
                None
                if getattr(process, "last_latent_heat_energy", None) is None
                else process.last_latent_heat_energy.copy(),
                getattr(
                    getattr(process, "condensation_strategy", None),
                    "last_latent_heat_energy",
                    None,
                ),
            )
            for process in self._processes
        )

    def _restore_auxiliary(self, auxiliary):
        """Validate per-process diagnostic state before restore."""
        if type(auxiliary) is not tuple or len(auxiliary) != len(
            self._processes
        ):
            raise ValueError("CPU auxiliary schema differs")
        for process, entry in zip(self._processes, auxiliary, strict=True):
            if type(entry) is not tuple or len(entry) != 2:
                raise ValueError("CPU auxiliary entry differs")
            energy, scalar = entry
            strategy = getattr(process, "condensation_strategy", None)
            if strategy is None or not hasattr(
                strategy, "last_latent_heat_energy"
            ):
                if energy is not None or scalar is not None:
                    raise ValueError("unexpected CPU auxiliary energy")
                continue
            if energy is not None:
                if (
                    type(energy) is not np.ndarray
                    or energy.shape != (self._state.particles.n_boxes,)
                    or energy.dtype != np.float64
                    or not np.all(np.isfinite(energy))
                ):
                    raise ValueError("invalid CPU auxiliary energy")
                process.last_latent_heat_energy = energy.copy()
            if scalar is not None and (
                type(scalar) not in (int, float) or not np.isfinite(scalar)
            ):
                raise ValueError("invalid CPU auxiliary scalar energy")
            strategy.last_latent_heat_energy = scalar

    @classmethod
    def resume(cls, checkpoint, process, *, capture_citations=False):
        """Restore identical declared process configurations and CPU RNG.

        A subclass factory must initialize and return a single owner for
        the checkpoint arguments. Replaying the same constructor call
        before returning a different instance is unsupported. The first
        identical invocation cannot be distinguished from the intended
        restart. Use the owner only after resume returns successfully.
        """
        if (
            type(checkpoint) is not CPUCheckpoint
            or type(checkpoint.schema_version) is not int
            or checkpoint.schema_version not in (2, 3, 4)
        ):
            raise ValueError("unsupported native CPU checkpoint")
        if (
            type(checkpoint.completed_steps) is not int
            or checkpoint.completed_steps < 0
        ):
            raise ValueError("invalid accepted step count")
        coupling = None
        if checkpoint.schema_version == 3:
            if not checkpoint.processes:
                raise ValueError("missing statistical coupling identity")
            state, coupling = StatisticalCoupling.unpack(
                checkpoint.state, checkpoint.processes[-1]
            )
        else:
            state = unpack_native(
                checkpoint.state, bulk=checkpoint.schema_version == 4
            )
        options = dict(
            time_step=checkpoint.time_step,
            time=checkpoint.time,
            root_seed=checkpoint.root_seed,
            box_ids=checkpoint.box_ids,
            statistical_coupling=coupling,
        )
        if capture_citations:
            options["capture_citations"] = True
        if coupling is not None and checkpoint.completed_steps:
            owner = _resume_statistical(cls, state, process, options)
        else:
            owner = cls(state, process, **options)
        if owner._plans != checkpoint.processes:
            raise ValueError(
                "CPU process configuration/order differs from checkpoint"
            )
        owner._context = CPUExecutionContext._restore(
            checkpoint.rng,
            root_seed=checkpoint.root_seed,
            box_ids=checkpoint.box_ids,
            namespaces={p._namespace for p in owner._processes},
        )
        owner._restore_auxiliary(checkpoint.auxiliary)
        if owner._citations is not None:
            owner._citations.resumed = True
            owner._citations.gaps.add("Prior checkpoint history is unverified")
        owner.completed_steps = checkpoint.completed_steps
        return owner
