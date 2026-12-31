"""Owned preparation, execution and observation of native Warp simulations.

Construction is routed through runnable preparation. Primary arrays and process
sidecars remain private and resident until an explicit observation. Warp CPU is
an explicit regression target; requesting CUDA never falls back to the CPU.
"""

from __future__ import annotations

from contextlib import contextmanager
from math import isfinite
from numbers import Integral
from threading import RLock
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from particula.execution.prepared_statistical_coagulation import (
        PreparedStatisticalCoagulation,
    )
    from particula.execution.prepared_statistical_source_loss import (
        PreparedStatisticalSourceLoss,
    )

from particula.aerosol import Aerosol
from particula.execution import Backend, Device
from particula.execution.prepared_types import (
    SimulationCheckpoint,
    SimulationDiagnostics,
    StatisticalPipelineCheckpoint,
)
from particula.particles.statistical_particle_data import (
    StatisticalParticleData,
)


class PreparedSimulation:
    """Own a fixed-layout simulation and its explicit CPU observation boundary.

    Use a runnable's ``prepare`` method to construct this object. ``step`` and
    ``run`` enqueue work without downloading state. ``synchronize`` waits for
    pending work, and ``snapshot`` returns detached CPU data for analysis.
    Closing waits for outstanding work and releases owned storage without an
    automatic download. Instances serialize their own operations.
    """

    _particle_start_clocks: tuple[float, ...]
    _pipeline: Any
    _statistical_layout: Any
    _statistical_particles: Any
    _wp: Any
    _device: Device
    _time_step: float
    _lock: Any
    _closed: bool
    _last_steps: int
    _last_time: float
    _operations: tuple[Callable[[], None], ...] | None
    _session: Any
    _registry: Any
    _guard: Any
    _stream: Any
    _diagnostics: Callable[[], Any] | None
    _refresh: Callable[[], None] | None
    _device_failure: Any
    _bindings: dict[str, Any]
    _observers: list[Callable[[], Any]]
    _plans: tuple[Any, ...]
    _auxiliary: dict[str, Any]
    _capture: Any
    _initial_time: float
    _clock: Any
    _extension_fields: Any
    _extension_state: dict[str, dict[str, Any]]
    _rollback: Any
    _policy_change: Any
    _last_rejection: Any
    _adaptive_allocation: dict
    _host_context: Any

    def __init__(self) -> None:
        """Reject direct construction without a validated process plan."""
        raise TypeError("Create a PreparedSimulation with runnable.prepare()")

    @classmethod
    def _upload(
        cls,
        aerosol: Aerosol,
        *,
        device: Device,
        time_step: float,
        root_seed: int = 0,
        logical_box_ids: tuple[str, ...] | None = None,
    ) -> PreparedSimulation:
        """Upload preflighted state and own its exact resident binding."""
        from particula._cpu_batch import duration
        from particula.execution.gpu_resources import GPUResourceRegistry
        from particula.execution.gpu_session import (
            ResidentStepGuard,
            _preflight_cpu_session,
            setup_resident_session,
        )

        if type(aerosol) is not Aerosol:
            raise TypeError("prepared execution requires a native Aerosol")
        if type(device) is not Device or device.backend is not Backend.WARP:
            raise ValueError("prepared execution requires Backend.WARP")
        dt = duration(time_step, 1)
        _preflight_cpu_session(
            aerosol.particles, aerosol.gas, aerosol.environment, device
        )
        result = cls._empty(device, dt)
        wp = result._wp
        target = result._device.native
        try:
            with result._scope():
                result._session = setup_resident_session(
                    aerosol.particles,
                    aerosol.gas,
                    aerosol.environment,
                    result._device,
                    root_seed=root_seed,
                    logical_box_ids=logical_box_ids,
                )
                result._device_failure = wp.zeros(
                    1, dtype=wp.int32, device=target
                )
                from particula.execution.field_buffers import FieldBuffers
                from particula.extension_fields import field_dimensions

                result._extension_fields = FieldBuffers.upload(
                    aerosol.fields,
                    field_dimensions(aerosol.particles, aerosol.gas),
                    result.device.native,
                )
                result._registry = GPUResourceRegistry(result._session)
                result._guard = ResidentStepGuard(
                    result._session, result._registry
                )
        except BaseException:
            # Uploaded host buffers and native arrays must outlive queued work
            # even when construction fails before a guard can be published.
            result._wait()
            raise
        return result

    @classmethod
    def _empty(cls, device: Device, time_step: float) -> PreparedSimulation:
        """Create an owner and stream before either upload or exact restart."""
        import warp as wp

        target = wp.get_device(device.native)
        result = object.__new__(cls)
        result._wp = wp
        result._device = Device(Backend.WARP, str(target))
        result._time_step = time_step
        result._lock = RLock()
        result._closed = False
        result._last_steps = 0
        result._last_time = 0.0
        result._initial_time = 0.0
        result._rollback = None
        result._policy_change = None
        result._last_rejection = None
        result._adaptive_allocation = {}
        result._operations = None
        result._session = None
        result._registry = None
        result._guard = None
        result._diagnostics = None
        result._refresh = None
        result._device_failure = None
        result._bindings = {}
        result._observers = []
        result._plans = ()
        result._auxiliary = {}
        result._capture = None
        result._clock = None
        result._extension_fields = None
        result._extension_state = {}
        result._host_context = None
        result._particle_start_clocks = ()
        result._pipeline = None
        result._statistical_layout = None
        result._statistical_particles = None
        result._stream = wp.Stream(target) if target.is_cuda else None
        return result

    def _bind(
        self, plans: tuple[Any, ...], *, statistical_precursor=-1
    ) -> None:
        """Compile a validated process plan against the owned resident state."""
        from particula.execution.prepared_cohort import wrap_cohort_operations
        from particula.execution.prepared_diagnostics import setup_diagnostics
        from particula.execution.prepared_particle_fields import (
            wrap_particle_fields,
        )
        from particula.execution.prepared_processes import _compile_process
        from particula.execution.prepared_updates import compose_operations

        with self._scope():
            self._plans = plans
            from particula.execution.preparation_context import (
                BuiltinPreparationContext,
            )
            from particula.execution.prepared_extensions import (
                compile_extension,
            )
            from particula.execution.process_extensions import _RegisteredPlan

            if self._statistical_layout is not None:
                from particula.gpu.statistical_particles import (
                    to_warp_statistical_particles,
                )

                if self._statistical_layout.quadrature != "subgroup":
                    # Snapshots and restarts reconstruct each clock from its
                    # original value plus the owner's accumulated duration.
                    self._particle_start_clocks = tuple(
                        {
                            float(box.clock)
                            for box in self._statistical_layout.template.boxes
                        }
                    )
                self._statistical_particles = to_warp_statistical_particles(
                    self._statistical_layout.template,
                    device=self.device.native,
                )
            context = BuiltinPreparationContext(
                wp=self._wp,
                session=self._session,
                registry=self._registry,
                device=self.device,
                time_step=self.time_step,
                failure=self._device_failure,
                plans=plans,
                fields=self._extension_fields,
                bindings=self._bindings,
                auxiliary=self._auxiliary,
                observers=self._observers,
                statistical_layout=self._statistical_layout,
                statistical_particles=self._statistical_particles,
            )
            crossing = next((p for p in plans if p.family == "crossings"), None)
            if crossing is not None:
                from particula.execution.prepared_crossings import (
                    PreparedCrossings,
                )

                context.crossings = PreparedCrossings(
                    context, crossing.values["diameter"]
                )
            operations = tuple(
                compile_extension(plan, self)
                if type(plan) is _RegisteredPlan
                else _compile_process(plan, context)
                for plan in plans
            )
            if context.crossings is not None:
                operations = tuple(
                    context.crossings.wrap(op, plan.family, context.bindings)
                    for op, plan in zip(operations, plans, strict=True)
                )
            operations = wrap_particle_fields(context, plans, operations)
            operations = wrap_cohort_operations(context, plans, operations)
            coag = self._bindings.get("coagulation")
            if coag is not None and coag.adaptive is not None:
                from particula.gpu.kernels._coagulation_subcycling import (
                    wrap_subcycles,
                )

                operations = wrap_subcycles(
                    operations, plans, coag, self._device_failure
                )
            composed = compose_operations(
                context, plans, operations, statistical_precursor
            )
            self._refresh = context.refresh
            self._operations = composed
            if self._clock is not None:
                from particula.execution.prepared_extensions import (
                    clock_operation,
                )

                self._operations += (clock_operation(self),)
            self._diagnostics = setup_diagnostics(self)
            if self._statistical_layout is not None:
                from particula.gpu.statistical_condensation import (
                    _bind_shape_diagnostics,
                )

                self._diagnostics = _bind_shape_diagnostics(self)
            self._plans = plans

            if coag is not None and coag.adaptive is not None:
                from particula.execution.prepared_subcycling import (
                    rollback_buffers,
                )

                self._rollback = rollback_buffers(self, coag)

    @contextmanager
    def _scope(self):
        """Select this owner's device/stream without inter-stream events."""
        with self._wp.ScopedDevice(self._device.native):
            with self._wp.ScopedStream(self._stream, sync_enter=False):
                yield

    def _require_active(self) -> None:
        """Reject terminal state before observing or enqueueing anything."""
        from particula.execution.gpu_session import ResidentLifecycle

        if self._closed:
            raise RuntimeError("prepared simulation is closed")
        if self._session.lifecycle is not ResidentLifecycle.ACTIVE:
            raise RuntimeError("prepared simulation is faulted")
        self._guard.assert_step_closed()

    def _wait(self) -> None:
        """Wait only for this simulation's CUDA stream (CPU work is eager)."""
        if self._stream is not None:
            self._wp.synchronize_stream(self._stream)

    def _fault(self) -> None:
        """Preserve resident fault and graph invalidation semantics."""
        from particula.execution.gpu_session import (
            _fault_resident_session_with_context,
        )

        # Revoke first, but retain the graph until outstanding work completes.
        if self._capture is not None:
            self._capture.invalidate()
        _fault_resident_session_with_context(
            self._session, self._registry, self._guard
        )

    @property
    def device(self) -> Device:
        """Return the explicit backend and canonical native device."""
        return self._device

    @property
    def time_step(self) -> float:
        """Return the frozen duration of one process sequence, in seconds."""
        return self._time_step

    @property
    def completed_steps(self) -> int:
        """Return enqueued steps; synchronization establishes device success."""
        with self._lock:
            if self._closed:
                return self._last_steps
            return self._guard.completed_steps

    @property
    def simulated_time(self) -> float:
        """Return enqueued simulated time in seconds."""
        with self._lock:
            if self._closed:
                return self._last_time
            return float(self._guard.simulated_time)

    @property
    def current_time(self) -> float:
        """Return absolute enqueued time [s], including the initial time."""
        return self._initial_time + self.simulated_time

    @property
    def closed(self) -> bool:
        """Report whether owned resources have been released."""
        return self._closed

    def _validate_particle_clocks(self) -> None:
        """Check particle clocks before launching a shared node step.

        A zero-duration call is a no-op. Gas-only mechanisms leave particle
        clocks unchanged. Check the same sums used by snapshot restoration,
        including the elapsed seconds recovered from any checkpoint.

        Raises:
            ValueError: A positive interval rounds away or overflows in a box.
        """
        if not self._particle_start_clocks or not self._time_step:
            return
        elapsed = float(self._guard.simulated_time)
        next_elapsed = elapsed + self._time_step
        for start in self._particle_start_clocks:
            next_clock = start + next_elapsed
            if not isfinite(next_clock) or next_clock <= start + elapsed:
                if self._pipeline is not None:
                    process = "cycle"
                elif self._statistical_layout.quadrature == "rank":
                    process = "chemistry"
                else:
                    process = "condensation"
                raise ValueError(f"statistical {process} clock cannot advance")

    def step(self) -> None:
        """Advance one frozen process sequence.

        Adaptive coagulation observes commit status and restores an exhausted
        outer step on-device. Fixed steps defer observation.

        A launch failure faults the binding. Earlier writes are not rolled back.
        Asynchronous errors surface at a later synchronization or snapshot.
        """
        with self._lock:
            self._require_active()
            if self._operations is None:
                raise RuntimeError("prepared process plan has not been bound")
            self._validate_particle_clocks()
            token = self._guard.begin_step(self._time_step)
            restored = False
            try:
                with self._scope():
                    if self._rollback is not None:
                        for live, backup in self._rollback:
                            self._wp.copy(backup, live)
                    if self._capture is None:
                        for operation in self._operations:
                            operation()
                    else:
                        from particula.execution.prepared_capture import replay

                        replay(self)
                    if self._rollback is not None:
                        failure = self._finish_adaptive_step()
                        if failure is not None:
                            self._guard._abort_step(token)
                            restored = True
                            raise failure
                self._guard.complete_step(token)
            except BaseException:
                if restored:
                    raise
                try:
                    self._guard._abort_step(token)
                finally:
                    self._fault()
                raise

    def _finish_adaptive_step(self):
        """Observe status once and restore before releasing a rejected token."""
        code = int(self._device_failure.numpy()[0])
        if code in (11, 13):
            from copy import deepcopy

            call = self._bindings["coagulation"]
            error = call.adaptive.rejection(call, code)
            self._last_rejection = deepcopy(error.diagnostics)
            for live, backup in self._rollback:
                self._wp.copy(live, backup)
            self._wait()
            return error
        if code:
            self._check_device_failure(code)
        return None

    def run(self, steps: int) -> None:
        """Enqueue a nonnegative integer number of fixed-duration steps."""
        if isinstance(steps, bool) or not isinstance(steps, Integral):
            raise TypeError("steps must be a non-boolean integer")
        if steps < 0:
            raise ValueError("steps must be nonnegative")
        with self._lock:
            self._require_active()
            for _ in range(steps):
                self.step()

    def synchronize(self) -> None:
        """Wait for pending work and surface asynchronous execution failures."""
        with self._lock:
            self._require_active()
            try:
                self._wait()
                with self._scope():
                    failure = int(self._device_failure.numpy()[0])
                    self._check_device_failure(failure)
            except BaseException:
                self._fault()
                raise

    def _check_device_failure(self, failure):
        """Interpret the compact device status on the owner stream."""
        messages = {
            2: ("Brownian GPU coagulation requires equal active counts"),
            3: "ion source capacity exhausted",
            4: "ion source Poisson mean exceeds supported range",
            5: "ion cleanup requires unit active counts",
            6: "seed cohort lineage invariant violated",
            7: (
                "atmospheric coagulation requires valid unit ions "
                "and a supported model environment"
            ),
            8: "ion attachment rate is unsupported",
            9: ("coagulation budget exceeded; reduce timestep"),
            10: "pair exceeds van der Waals capture table domain",
            12: "invalid coagulation rate majorant",
            14: "crossings require finite, monotonically growing volume",
            15: "Thermal resistance must be positive and finite and the "
            "mass transfer proposal must be finite",
            16: "gated precursor needs finite positive vapor pressure",
            17: "invalid derived precursor saturation",
            90: "GPU process produced invalid field values",
            91: "GPU particle-field event contract violated",
            92: "statistical event failed: check capacity, forcing or limits",
            93: "statistical exchange capacity or numeric range exceeded",
            94: "ion-only particles must reside in the explicit pools",
            95: "LF2013 requires charges in [-100, 100]",
            96: "statistical exchange subgroup IDs exhausted",
            97: "source gas debit is outside representable inventory",
        }
        if failure == 1 and "condensation" in self._bindings:
            provider = getattr(
                self._bindings["condensation"].prepared, "provider", None
            )
            if provider is not None:
                message = provider.failure_message()
                if message:
                    raise ValueError(message)
        if failure == 9:
            self._bindings["coagulation"].check_admission()
        if failure in messages:
            raise ValueError(messages[failure])
        for observe in self._observers:
            observe()
        if failure >= 100:
            raise ValueError(f"custom GPU process reported failure {failure}")
        if failure:
            raise ValueError(
                "prepared nucleation failed; dependent work stopped"
            )

    def snapshot(self) -> Aerosol | Aerosol[StatisticalParticleData]:
        """Download detached native CPU state, preserving names and measures.

        Snapshot arrays never alias initial state, resident state, or earlier
        snapshots, including when explicitly targeting Warp CPU. Derived vapor
        pressure and random streams belong to execution/checkpoint state rather
        than the CPU aerosol schema.

        Returns:
            An independent aerosol with the original particle representation.
            Fitted statistical particles retain their rows and material order.
        """
        from particula.gpu.conversion import (
            from_warp_environment_data,
            from_warp_gas_data,
            from_warp_particle_data,
        )

        with self._lock:
            self.synchronize()
            with self._scope():
                particles = from_warp_particle_data(
                    self._session.particles, sync=False
                ).copy()
                gas = from_warp_gas_data(
                    self._session.gas,
                    name=list(self._session.metadata.gas_names),
                    sync=False,
                ).copy()
                environment = from_warp_environment_data(
                    self._session.environment, sync=False
                ).copy()
                if self._pipeline is not None:
                    particles = self._pipeline.restore(
                        particles, self.simulated_time
                    )
                    fields = None
                elif self._statistical_layout is not None:
                    layout = self._statistical_layout
                    if layout.quadrature == "subgroup":
                        # Gas-only chemistry never advances a particle clock.
                        particles = layout.template.copy()
                    else:
                        restored = layout.restore(
                            particles,
                            self.simulated_time,
                            allow_retirement=any(
                                plan.family == "condensation"
                                for plan in self._plans
                            ),
                        )
                        return Aerosol._from_restored_statistical(
                            restored, gas, environment
                        )
                    fields = None
                else:
                    fields = (
                        self._extension_fields.download()
                        if self._extension_fields is not None
                        else None
                    )
                return Aerosol(
                    fields=fields,
                    particles=particles,
                    gas=gas,
                    environment=environment,
                )

    def diagnostics(self) -> SimulationDiagnostics:
        """Observe detached box/species reductions without downloading slots.

        Returns:
            SimulationDiagnostics with number, charge and mass concentrations,
            active-slot counts, forcing, and optional last-step latent energy.
        """
        with self._lock:
            self.synchronize()
            if self._diagnostics is None:
                raise RuntimeError("diagnostics are not prepared")
            try:
                with self._scope():
                    return self._diagnostics()
            except BaseException:
                self._fault()
                raise

    def coagulation_diagnostics(
        self, *, include_pairs: bool = False
    ) -> dict[str, Any]:
        """Observe compact work counts for the latest successful coagulation.

        Counts describe this owner since preparation/restart; fresh owners
        report zeros until a step runs. Capture recording does not advance them.
        With include_pairs=True the ordered collision log is downloaded. Each
        adaptive pass ends at pair_end_offsets[pass, box]. Entries beyond
        the final offset are unused. This observer never downloads particles.
        """
        from copy import deepcopy

        with self._lock:
            self.synchronize()
            binding = self._bindings.get("coagulation")
            if binding is None:
                raise ValueError("simulation has no coagulation process")
            with self._scope():
                pairs = {}
                if include_pairs:
                    log = (
                        binding.adaptive.pairs
                        if binding.adaptive is not None
                        else binding.collision_pairs
                    )
                    pairs["collision_pairs"] = log.numpy().copy()
                if binding.adaptive is not None:
                    return dict(
                        binding.adaptive.diagnostics(binding),
                        **pairs,
                        last_rejection=deepcopy(self._last_rejection),
                        policy_change=deepcopy(self._policy_change),
                        allocation_bytes=self._adaptive_allocation.copy(),
                    )
                report = binding.budget_report.numpy().copy()
                counts = binding.work_counts.numpy().copy()
                accepted = binding.n_collisions.numpy().copy()
                # Checkpoints retain collision outputs, not last-step scratch.
                accepted[report[:, 2] == 0] = 0
                return {
                    **pairs,
                    "expected_trials": report[:, 0],
                    "required_trials": report[:, 1],
                    "available_trials": report[:, 2],
                    "max_time_step": report[:, 3],
                    "scheduled_trials": counts[:, 0],
                    "attempted_trials": counts[:, 1],
                    "accepted_collisions": accepted,
                }

    @property
    def gas_names(self) -> tuple[str, ...]:
        """Return the fixed full-gas order for updates and analysis."""
        with self._lock:
            self._require_active()
            return self._session.metadata.gas_names

    def update_environment(
        self, *, temperature=None, pressure=None, saturation_ratio=None
    ) -> None:
        """Replace specified environment fields between run segments.

        Temperature [K] and pressure [Pa] accept scalars or per-box vectors.
        Saturation accepts a scalar, full-gas vector or box-by-gas matrix; it
        is externally prescribed when no condensation model is present. With
        condensation, saturation is derived and cannot be prescribed here.
        This explicit forcing boundary waits for prior work and its uploads.
        Invalid values reject before any resident field is changed.
        """
        from particula.execution.prepared_updates import (
            apply_forcing,
            forcing_array,
        )

        with self._lock:
            self._require_active()
            if saturation_ratio is not None and self._refresh is not None:
                raise ValueError("condensation owns derived saturation_ratio")
            if all(
                value is None
                for value in (temperature, pressure, saturation_ratio)
            ):
                raise ValueError("supply at least one environment field")
            environment = self._session.environment
            updates = []
            fields = {}
            for name, value, positive in (
                ("temperature", temperature, True),
                ("pressure", pressure, True),
                ("saturation_ratio", saturation_ratio, False),
            ):
                if value is not None:
                    target = getattr(environment, name)
                    values = forcing_array(
                        value, target.shape, name, positive=positive
                    )
                    updates.append((target, values))
                    fields[name] = values
            if self._pipeline is not None:
                self._pipeline.validate_forcing(self, fields)
            apply_forcing(self, tuple(updates))

    def update_gas(self, concentration) -> None:
        """Replace full-gas concentration [kg/m³] between run segments.

        Accept a full-gas vector or box-by-gas matrix in ``gas_names`` order.
        This explicit boundary waits for pending work, uploads owned values,
        and refreshes derived saturation when condensation supplies its law.
        It leaves particle state and process configuration unchanged.
        """
        from particula.execution.prepared_updates import (
            apply_forcing,
            forcing_array,
        )

        with self._lock:
            self._require_active()
            target = self._session.gas.concentration
            values = forcing_array(
                concentration, target.shape, "concentration", positive=False
            )
            if self._pipeline is not None:
                self._pipeline.validate_forcing(self, {}, values)
            apply_forcing(self, ((target, values),))

    def ion_source_diagnostics(self):
        """Return cumulative injected pairs and mass [kg] for each box.

        This explicit observation synchronizes and returns detached arrays.
        Mass is extensive, in the native particle species order.
        """
        import numpy as np

        with self._lock:
            self.synchronize()
            source = next(
                (p for p in self._plans if p.family == "ion_source"), None
            )
            if source is None:
                raise ValueError("simulation has no ion source")
            pairs = self._auxiliary["ion_source_pairs"].numpy().copy()
            mass = np.zeros((pairs.size, self._session.dimensions.n_species))
            for polarity in ("positive", "negative"):
                mass[:, source.values[polarity + "_species"]] = (
                    pairs * source.values[polarity + "_mass"]
                )
            return {"injected_pairs": pairs, "injected_mass": mass}

    def ion_cleanup_diagnostics(self):
        """Observe cumulative exported particles and mass [kg, box by species].

        Exported charge is exactly zero by construction. Returned arrays are
        detached; this explicit observation synchronizes the prepared owner.
        """
        with self._lock:
            self.synchronize()
            if "ion_export_mass" not in self._auxiliary:
                raise ValueError("simulation has no ion cleanup")
            return {
                "exported_particles": self._auxiliary["ion_export_particles"]
                .numpy()
                .copy(),
                "exported_mass": self._auxiliary["ion_export_mass"]
                .numpy()
                .copy(),
            }

    def crossing_observation(self):
        """Read cumulative per-box growth and merger counts at the current time.

        Returns:
            A detached CrossingObservation with raw counts, box identities,
            represented volumes [m³] and completed simulation time [s].

        Raises:
            ValueError: The observer is absent or a substep violated its
                monotone-growth contract.
        """
        from particula.execution.crossings import CrossingObservation

        with self._lock:
            self.synchronize()
            if "crossing_counts" not in self._auxiliary:
                raise ValueError("simulation has no diameter crossing observer")
            return CrossingObservation(
                self.current_time,
                self._session.metadata.stream.logical_box_ids,
                self._session.particles.volume.numpy().copy(),
                self._auxiliary["crossing_counts"].numpy().copy(),
                self._auxiliary["crossing_run_id"].numpy().tobytes(),
            )

    def cohort_diagnostics(self):
        """Observe detached per-box original-lineage outcome counts.

        Counts partition initial seeds into reached, captured and unresolved.
        Unresolved lineages are censored at the chosen observation end time.
        These are lineage counts, not the number of surviving particles.
        """
        with self._lock:
            self.synchronize()
            if "cohort_statistics" not in self._auxiliary:
                raise ValueError("simulation has no seed cohort")
            values = self._auxiliary["cohort_statistics"].numpy()
            return {
                name: values[:, column].copy()
                for column, name in enumerate(
                    ("initial", "reached", "captured", "unresolved")
                )
            }

    def checkpoint(
        self,
    ) -> SimulationCheckpoint | StatisticalPipelineCheckpoint:
        """Observe and save exact continuation bytes plus frozen configuration.

        Unlike a CPU snapshot, this in-memory checkpoint preserves random
        streams, GPU-only fields and step counters. Resume on the same device
        through the original runnable or an equivalently configured sequence.
        """
        from particula.execution.prepared_checkpoint import checkpoint

        with self._lock:
            saved = checkpoint(self)
            if self._pipeline is not None:
                with self._scope():
                    return self._pipeline.checkpoint(saved)
            return saved

    @property
    def ion_inventory(self):
        """Return a detached snapshot of the statistical ion inventory.

        Returns:
            A StatisticalIonInventory or None if no inventory is bound.
            Its counts array has shape (n_boxes, 3) with physical counts
            of positive ions, negative ions and neutral products, in that
            order, independent of the dry species order.
        """
        with self._lock:
            self.synchronize()
            with self._scope():
                return (
                    None
                    if self._pipeline is None
                    else self._pipeline.inventory()
                )

    @property
    def captured(self) -> bool:
        """Report whether subsequent steps use this owner's live CUDA graph."""
        with self._lock:
            return self._capture is not None and self._capture.valid

    def capture(self) -> None:
        """Record one CUDA timestep without executing it or advancing time.

        This explicit setup boundary synchronizes prior work. Later step/run
        calls replay the owned graph. Shape, process order, duration and buffer
        identities stay fixed; forcing updates may change values in place.
        Warp CPU rejects. Warp may instantiate its executable on first replay;
        performance measurements should warm up that replay separately.
        """
        from particula.execution.prepared_capture import capture

        with self._lock:
            capture(self)

    def uncapture(self) -> None:
        """Wait, release the graph and return to ordinary prepared execution."""
        with self._lock:
            self.synchronize()
            self._capture = None

    def close(self) -> None:
        """Wait and release owned storage without downloading a final state."""
        with self._lock:
            if self._closed:
                return
            self._guard.assert_step_closed()
            try:
                self._wait()
            finally:
                try:
                    self._session.close(self._registry, self._guard)
                finally:
                    self._last_steps = self._guard.completed_steps
                    self._last_time = float(self._guard.simulated_time)
                    self._closed = True
                    self._capture = None
                    self._operations = None
                    self._plans = ()
                    self._auxiliary = {}
                    self._observers = []
                    self._rollback = None
                    self._diagnostics = None
                    self._pipeline = None
                    self._statistical_layout = None
                    self._statistical_particles = None
                    self._refresh = None
                    self._device_failure = None
                    self._clock = None
                    self._extension_fields = None
                    self._extension_state = {}
                    self._host_context = None
                    self._bindings = {}
                    self._guard = self._registry = self._session = None
                    self._stream = None

    def __enter__(self) -> PreparedSimulation:
        """Enter an active simulation's explicit ownership scope."""
        self._require_active()
        return self

    def __exit__(self, *_exc: object) -> None:
        """Release resources on normal exit and exceptions."""
        self.close()


def _prepare_statistical_owner(
    process,
    aerosol,
    target,
    dt,
    initial_time,
    root_seed,
    logical_box_ids,
    subcycling,
    work_config,
    reduction,
):
    """Prepare an owner for the native statistical slot layout."""
    from particula.dynamics import Coagulation
    from particula.execution.prepared_statistical_coagulation import (
        PreparedStatisticalCoagulation,
    )
    from particula.execution.prepared_statistical_source_loss import (
        PreparedStatisticalSourceLoss,
    )

    args = (
        process,
        aerosol,
        target,
        dt,
        initial_time,
        root_seed,
        logical_box_ids,
    )
    if type(process) is Coagulation:
        return PreparedStatisticalCoagulation.prepare(
            *args, subcycling, work_config, reduction
        )
    if subcycling is not None or work_config is not None or reduction != "auto":
        raise ValueError(
            "source and loss owners require fixed source or loss controls"
        )
    return PreparedStatisticalSourceLoss.prepare(*args)


def _get_statistical_nodes(processes, aerosol, registry):
    """Share one fixed set of endpoints across chemistry and condensation.

    Particle chemistry always requires the full fitted ranks and water last.
    Gas-only mechanisms leave the template unchanged unless growth is present.
    Slot-changing operations retain their own dedicated owners.
    """
    from particula.dynamics import Coagulation, Dilution, Nucleation, WallLoss
    from particula.dynamics.chemistry.statistical import _validate_state
    from particula.dynamics.chemistry.statistical_adapter import (
        get_chemistry_nodes,
        get_chemistry_registry,
    )
    from particula.dynamics.condensation.statistical_condensation import (
        _get_node_aerosol,
    )
    from particula.execution.prepared_processes import (
        statistical_node_processes,
    )

    if (
        len(processes) == 1
        and registry is None
        and type(processes[0]) in (Coagulation, Dilution, Nucleation, WallLoss)
    ):
        return None, aerosol, None
    growth, chemistry, gas = statistical_node_processes(processes, registry)
    adapters = None
    if chemistry is not None or gas is not None:
        _validate_state(aerosol)
        adapters = get_chemistry_registry(chemistry, gas)
    if growth is None:
        layout, nodes = get_chemistry_nodes(chemistry or gas, aerosol)
    else:
        if chemistry is not None:
            chemistry.bound.validate_materials(aerosol.particles)
            if growth.statistical_water_index not in (
                None,
                aerosol.particles.n_species,
            ):
                raise ValueError(
                    "statistical particle chemistry requires water last"
                )
        layout, nodes = _get_node_aerosol(
            growth,
            aerosol,
            quadrature="rank" if chemistry is not None else "flank",
        )
    return layout, nodes, adapters


def _requires_pipeline(
    processes, aerosol, statistical_coupling, statistical_capacity, incompatible
):
    """Select the shared carrier only for statistical event compositions."""
    from particula.dynamics import Coagulation, Dilution, Nucleation, WallLoss
    from particula.particles.statistical_particle_data import (
        StatisticalParticleData,
    )

    if not processes:
        raise ValueError("prepared execution requires at least one process")
    requested = (
        statistical_coupling is not None or statistical_capacity is not None
    )
    if requested and not isinstance(aerosol.particles, StatisticalParticleData):
        raise ValueError("statistical controls require StatisticalParticleData")
    if not isinstance(aerosol.particles, StatisticalParticleData):
        return False
    mixed = len(processes) > 1 and any(
        type(process) in (Coagulation, Dilution, Nucleation, WallLoss)
        for process in processes
    )
    if not (requested or mixed):
        return False
    if any(value is not None for value in incompatible):
        raise NotImplementedError(
            "statistical pipelines require native fixed-step processes"
        )
    return True


def prepare_simulation(
    processes: tuple[Any, ...],
    aerosol: Aerosol,
    *,
    backend: Backend = Backend.WARP,
    device: str = "cuda:0",
    time_step: float,
    root_seed: int = 0,
    logical_box_ids: tuple[str, ...] | None = None,
    process_registry=None,
    condensation_reduction: str = "auto",
    coagulation_work_config=None,
    coagulation_subcycling=None,
    statistical_coupling=None,
    statistical_capacity=None,
    time: float = 0.0,
    _statistical_precursor: int = -1,
) -> (
    PreparedSimulation
    | PreparedStatisticalCoagulation
    | PreparedStatisticalSourceLoss
):
    """Validate the ordered process plan before uploading native state."""
    from particula._cpu_batch import duration, require_no_gas_budget
    from particula.execution._warp_runtime import require_warp

    require_no_gas_budget(aerosol, prepared=True)
    if backend is not Backend.WARP:
        raise ValueError("prepared execution requires Backend.WARP")
    require_warp()
    from particula.box_process import validate_time
    from particula.execution.gpu_session import _preflight_cpu_session
    from particula.execution.prepared_cohort import validate_cohort_plans
    from particula.execution.prepared_crossings import validate_crossings
    from particula.execution.prepared_ions import validate_ion_plans
    from particula.execution.prepared_processes import _plan_process

    initial_time = validate_time(time)
    target = Device(backend, device)
    dt = duration(time_step, 1)
    validate_time(initial_time + dt)
    if type(aerosol) is not Aerosol:
        raise TypeError("prepared execution requires a native Aerosol")
    from particula.particles.statistical_particle_data import (
        StatisticalParticleData,
    )

    if _requires_pipeline(
        processes,
        aerosol,
        statistical_coupling,
        statistical_capacity,
        (process_registry, coagulation_subcycling, coagulation_work_config),
    ):
        from particula.execution.prepared_statistical_pipeline import (
            prepare_pipeline,
        )

        return prepare_pipeline(
            processes,
            aerosol,
            target,
            dt,
            initial_time,
            root_seed,
            logical_box_ids,
            condensation_reduction,
            statistical_coupling,
            statistical_capacity,
        )
    statistical_layout = None
    if isinstance(aerosol.particles, StatisticalParticleData):
        statistical_layout, aerosol, process_registry = _get_statistical_nodes(
            processes, aerosol, process_registry
        )
        if statistical_layout is None:
            return _prepare_statistical_owner(
                processes[0],
                aerosol,
                target,
                dt,
                initial_time,
                root_seed,
                logical_box_ids,
                coagulation_subcycling,
                coagulation_work_config,
                condensation_reduction,
            )
    _preflight_cpu_session(
        aerosol.particles, aerosol.gas, aerosol.environment, target
    )
    from particula import _cpu_batch

    _cpu_batch.validate(aerosol)
    from particula.execution.prepared_extensions import plan_extension

    registry = (
        process_registry.snapshot() if process_registry is not None else None
    )
    plans = tuple(
        plan_extension(registry.resolve(process), process, aerosol)
        if registry is not None and registry.has_type(type(process))
        else _plan_process(process, aerosol)
        for process in processes
    )
    from particula.execution.prepared_condensation import configure_reduction
    from particula.execution.prepared_processes import (
        configure_coagulation_work,
        default_coagulation_work,
    )

    plans = configure_reduction(
        plans,
        condensation_reduction,
        (*aerosol.particles.masses.shape[:2], len(aerosol.gas.name)),
        device,
        statistical=(statistical_layout is not None),
    )
    if coagulation_work_config is None and coagulation_subcycling is None:
        coagulation_work_config = default_coagulation_work(
            plans, aerosol.particles, device
        )
    plans = configure_coagulation_work(
        plans, coagulation_work_config, coagulation_subcycling
    )
    from particula.execution.prepared_particle_fields import (
        validate_particle_fields,
    )
    from particula.execution.prepared_updates import (
        validate_extension_freshness,
    )

    validate_particle_fields(aerosol, plans)
    validate_extension_freshness(plans)
    validate_crossings(plans, target)
    validate_cohort_plans(plans)
    validate_ion_plans(plans)
    if len({plan.family for plan in plans}) != len(plans):
        raise ValueError(
            "prepared execution supports one occurrence per family"
        )
    from particula.execution.extension_rng import validate_streams

    validate_streams(
        plans,
        root_seed,
        logical_box_ids
        if logical_box_ids is not None
        else tuple(str(i) for i in range(aerosol.particles.n_boxes)),
    )
    if any(
        "subcycling" in p.values for p in plans if p.family == "coagulation"
    ):
        from particula.execution.prepared_subcycling import reserve_prepared

        reserve_prepared(aerosol, plans)
    owner = PreparedSimulation._upload(
        aerosol,
        device=target,
        time_step=dt,
        root_seed=root_seed,
        logical_box_ids=logical_box_ids,
    )
    try:
        owner._statistical_layout = statistical_layout
        owner._initial_time = initial_time
        owner._bind(plans, statistical_precursor=_statistical_precursor)
    except BaseException:
        owner.close()
        raise
    return owner
