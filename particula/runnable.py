"""Runnable process utilities for modifying Aerosol instances.

This module provides abstract and concrete classes for processes
that can modify or transform an Aerosol object over a simulation
time step.

Classes:
    - Runnable: Abstract base class requiring 'rate' and 'execute' methods.
    - RunnableSequence: Manages a sequence of Runnable processes.

Examples:
    ```py title="Chaining processes"
    process1 = SomeRunnableProcess()
    process2 = AnotherRunnableProcess()
    chained = process1 | process2
    final_aerosol = chained.execute(aerosol, time_step=1.0)
    ```
"""

from copy import copy
from dataclasses import fields
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np

# Check if tqdm is available for progress bars
try:
    from tqdm import tqdm
except ImportError:
    tqdm = None  # type: ignore[assignment]
    AVAILABLE_TQDM = False
else:
    AVAILABLE_TQDM = True


from particula import _cpu_batch
from particula._citation_guard import observed_step, seen_marks, unqualified
from particula.aerosol import Aerosol
from particula.particles.statistical_particle_data import (
    StatisticalParticleBox,
    StatisticalParticleData,
)

if TYPE_CHECKING:
    from particula.execution import Backend
    from particula.execution.prepared import PreparedSimulation
    from particula.execution.prepared_statistical_coagulation import (
        PreparedStatisticalCoagulation,
    )
    from particula.execution.prepared_statistical_source_loss import (
        PreparedStatisticalSourceLoss,
    )
    from particula.execution.prepared_types import (
        SimulationCheckpoint,
        StatisticalCoagulationCheckpoint,
        StatisticalPipelineCheckpoint,
        StatisticalSourceLossCheckpoint,
    )

    PreparedOwner: TypeAlias = (
        PreparedSimulation
        | PreparedStatisticalCoagulation
        | PreparedStatisticalSourceLoss
    )
    PreparedCheckpoint: TypeAlias = (
        SimulationCheckpoint
        | StatisticalCoagulationCheckpoint
        | StatisticalPipelineCheckpoint
        | StatisticalSourceLossCheckpoint
    )


def _rate_boxes(self, aerosol, observe=None):
    """Evaluate prepared boxes, optionally observing only their rate calls."""
    if not isinstance(aerosol, Aerosol):
        raise TypeError(f"{type(self).__name__} requires a native Aerosol")
    _cpu_batch.validate(aerosol)
    self._validate_batch(aerosol)
    candidate = _cpu_batch.detached(aerosol)
    results = []
    for box in range(aerosol.particles.n_boxes):
        worker = self._box_worker(box, aerosol.particles.n_boxes, None)
        state = _cpu_batch.box_view(candidate, box)
        rate = (
            worker._rate_box(state)
            if observe is None
            else observe(worker, state)
        )
        results.append(rate)
    return np.stack(results, axis=0)


class RunnableABC:
    """Abstract base class for processes modifying an Aerosol instance.

    The default drivers stage and execute single-box hooks across a batch.
    Implement ``_rate_box``, ``_execute_box``, and ``_writer_fields`` to use
    this transaction boundary. Existing subclasses overriding public methods
    retain their own execution and validation responsibilities.

    Methods:
        - rate: Calculate and return the rate of the process.
        - execute: Apply the process logic to the Aerosol over a specified
            time.
        - __or__: Chain two processes using the '|' operator.

    Examples:
        ```py title="Defining a Custom Process"
        class CustomProcess(Runnable):
            def rate(self, aerosol):
                return 42

            def execute(self, aerosol, time_step, sub_steps=1):
                # Modify aerosol here
                return aerosol
        ```

    References:
        - No references available yet.
    """

    def rate(self, aerosol: Aerosol) -> Any:
        """Evaluate detached box hooks and retain a leading box axis."""
        if seen_marks() is None:
            return _rate_boxes(self, aerosol)
        from particula.execution._cpu_citations import run_rate_query

        return run_rate_query(_rate_boxes, self, aerosol)

    @observed_step
    def execute(  # noqa: C901
        self,
        aerosol: Aerosol,
        time_step: float,
        sub_steps: int = 1,
        *,
        context=None,
        time: float = 0.0,
    ) -> Aerosol:
        """Advance every box, committing atomically after each process substep.

        Contexts own independent logical-box random streams. Completed substeps
        remain committed if a later one fails. Custom subclasses overriding
        this method retain responsibility for their own execution semantics.
        """
        from particula import _cpu_batch
        from particula.box_process import validate_time
        from particula.execution import CPUExecutionContext

        validate_time(time)
        step = _cpu_batch.duration(time_step, sub_steps)
        maximum = getattr(self, "_maximum_sub_steps", None)
        if maximum is not None and sub_steps > maximum:
            raise ValueError(f"sub_steps must not exceed {maximum}")
        if not isinstance(aerosol, Aerosol):
            raise TypeError(f"{type(self).__name__} requires a native Aerosol")
        writers = self._writer_fields(aerosol)
        _cpu_batch.validate(aerosol, writers)
        self._validate_batch(aerosol)
        boxes = aerosol.particles.n_boxes
        if context is not None:
            if not isinstance(context, CPUExecutionContext):
                raise TypeError("context must be CPUExecutionContext")
            context._begin(boxes)
        if boxes > 1 and self._is_stochastic(aerosol) and context is None:
            raise ValueError("stochastic multi-box execution requires context")
        for _ in range(sub_steps):
            _cpu_batch.validate(aerosol, writers)
            transaction = None if context is None else context._begin(boxes)
            candidate = _cpu_batch.detached(aerosol)
            workers = []
            for box in range(boxes):
                worker = self._box_worker(box, boxes, transaction)
                view = _cpu_batch.box_view(candidate, box)
                result = worker._advance_box(view, step)
                if result is not view:
                    raise ValueError(
                        "CPU box hooks must retain aerosol identity"
                    )
                workers.append(worker)
            if step == 0:
                continue
            commit_workers = self._prepare_commit(workers, context is not None)
            self._publish_batch(aerosol, candidate, writers)
            if transaction is not None:
                transaction.commit()
            commit_workers()
        return aerosol

    def _publish_batch(self, aerosol, candidate, writers):
        """Commit all boxes together after successful staging."""
        _cpu_batch.publish(aerosol, candidate, writers)

    def _validate_batch(self, aerosol):
        """Validate process-wide controls before staging boxes."""

    def _writer_fields(self, aerosol):
        """Declare numeric destinations for transactional publication."""
        raise NotImplementedError

    def _is_stochastic(self, aerosol):
        """Report whether this process requires independent box streams."""
        return False

    def _box_worker(self, box, boxes, transaction):
        """Create isolated hook state for a single box."""
        return copy(self)

    def _prepare_commit(self, workers, uses_context):
        """Prepare a non-failing diagnostics publisher before numeric writes."""
        return lambda: None

    def _rate_box(self, aerosol):
        """Evaluate the single-box numerical building block."""
        raise NotImplementedError

    def _advance_box(self, aerosol, time_step):
        """Dispatch one staged interval through the native extension seam."""
        return self._execute_box(aerosol, time_step, sub_steps=1)

    def _execute_box(self, aerosol, time_step, sub_steps=1):
        """Execute the single-box numerical building block."""
        raise NotImplementedError

    def prepare(
        self,
        aerosol: Aerosol,
        *,
        time_step: float,
        backend: "Backend | None" = None,
        device: str = "cuda:0",
        root_seed: int = 0,
        logical_box_ids=None,
        process_registry=None,
        condensation_reduction: str = "auto",
        coagulation_work_config=None,
        coagulation_subcycling=None,
        statistical_coupling=None,
        statistical_capacity=None,
        time: float = 0.0,
    ) -> "PreparedOwner":
        """Upload native state once and prepare supported resident GPU physics.

        Args:
            aerosol: Initial native particle, gas and environment state.
            time_step: Fixed duration of each complete process cycle [s].
            backend: Backend.WARP by default; CPU execution uses execute().
            device: Explicit Warp device, default CUDA device zero.
            root_seed: Seed for persistent random streams. In a coupled
                statistical cycle, collisions, binomial loss and ion events
                share one counter per logical box. Fresh preparation resets
                counters, so choose a new seed for an independent segment.
            logical_box_ids: Optional stable identities in physical box order.
            process_registry: Exact-type custom GPU adapter registrations.
            condensation_reduction: Slot summation mode (auto, serial, chunked).
            coagulation_work_config: Coagulation budgets and maximum parallel
                pair-search lanes per box (CoagulationWorkConfig).
            coagulation_subcycling: Optional bounded adaptive policy.
            statistical_coupling: Optional end-of-cycle ions and exchange.
            statistical_capacity: Fixed flank slots per statistical box,
                including vacant slots for births, daughters and transfers.
            time: Absolute initial simulation time [s].

        Returns:
            An owned prepared simulation. Use its context manager or close().
            snapshot() returns detached CPU state for analysis and plotting.

        Raises:
            ValueError: If process physics or state cannot be represented.
            RuntimeError: If the requested runtime/device is unavailable.
        """
        from particula.execution import Backend
        from particula.execution.prepared import prepare_simulation

        return prepare_simulation(
            (self,),
            aerosol,
            backend=Backend.WARP if backend is None else backend,
            device=device,
            time_step=time_step,
            root_seed=root_seed,
            logical_box_ids=logical_box_ids,
            process_registry=process_registry,
            condensation_reduction=condensation_reduction,
            coagulation_work_config=coagulation_work_config,
            coagulation_subcycling=coagulation_subcycling,
            statistical_coupling=statistical_coupling,
            statistical_capacity=statistical_capacity,
            time=time,
        )

    def resume(
        self,
        checkpoint: "PreparedCheckpoint",
        *,
        backend: "Backend | None" = None,
        device: str | None = None,
        process_registry=None,
        retry_subcycling=None,
    ) -> "PreparedOwner":
        """Resume exact saved state using the same process configuration.

        Args:
            checkpoint: Exact continuation returned by a prepared owner.
            backend: Backend.WARP by default.
            device: Exact checkpoint device by default; migration rejects.
            process_registry: Compatible caller-supplied GPU implementations.
            retry_subcycling: Explicitly relax a saved adaptive coagulation
                policy while retaining the outer timestep and random streams.

        Returns:
            A new owner preserving state, RNG words, timestep and counters.
            Capture is explicit again; native graph handles are never restored.

        Raises:
            ValueError: If configuration, order, schema or device differs, or
                current population cannot be admitted (e.g. unequal Brownian
                counts after a later process injected new particles).
        """
        from particula.execution import Backend
        from particula.execution.prepared_checkpoint import resume_simulation

        return resume_simulation(
            (self,),
            checkpoint,
            backend=Backend.WARP if backend is None else backend,
            device=device,
            process_registry=process_registry,
            retry_subcycling=retry_subcycling,
        )

    def __or__(self, other: "RunnableABC") -> "RunnableSequence":
        """Chain this Runnable with another using the '|' operator.

        This method enables an easy way to sequence processes, so they
        can be executed in a defined order.

        Args:
            other: Another Runnable to append after this one.

        Returns:
            A sequence containing both processes.

        Examples:
            ```py title="Chaining two processes"
            combined_process = process1 | process2
            final_aerosol = combined_process.execute(aerosol, time_step=1.0)
            ```
        """
        sequence = RunnableSequence()
        sequence.add_process(self)
        sequence.add_process(other)
        return sequence


def _accepts_end_time(process):
    """Only send the private endpoint through explicitly supporting methods."""
    from inspect import Parameter, signature

    from particula.cpu_transfer import CPUTransfer

    if isinstance(process, CPUTransfer) and not _accepts_end_time(
        process.process
    ):
        return False
    try:
        params = signature(process.execute, follow_wrapped=False).parameters
    except (TypeError, ValueError):
        return False
    end = params.get("_end_time")
    return end is not None and end.kind in (
        Parameter.KEYWORD_ONLY,
        Parameter.POSITIONAL_OR_KEYWORD,
    )


def _gas_budget(processes, aerosol, time):
    """Admit one timed gas ledger on the native CPU state."""
    from particula.cpu_transfer import CPUTransfer
    from particula.dynamics.chemistry.process import GasChemistry

    owners = []
    for leaf in processes:
        process = leaf.process if isinstance(leaf, CPUTransfer) else leaf
        if isinstance(process, GasChemistry) and process._budget is not None:
            # Recomputing start + (stop - start) can cross a forcing jump.
            if not _accepts_end_time(leaf):
                raise ValueError("gas budget owner must accept the exact stop")
            owners.append(process)
    if not owners:
        from particula._cpu_batch import require_no_gas_budget

        require_no_gas_budget(aerosol)
        return None
    if len(owners) > 1:
        raise ValueError("only one gas budget may own an aerosol")
    owner = owners[0]
    owner._budget.check(aerosol, time)
    owner.validate(aerosol)
    for process in processes:
        if isinstance(process, CPUTransfer):
            process = process.process
        if process is not owner:
            owner._budget.check_neighbor(process, aerosol)
    return owner


def _cycle_options(process, owner, start, stop):
    """Pass the scheduler's exact bounds without changing untimed APIs."""
    from particula.box_process import BoxProcess
    from particula.cpu_transfer import CPUTransfer

    inner = process.process if isinstance(process, CPUTransfer) else process
    if not isinstance(inner, BoxProcess):
        return {}
    if owner is not None and (inner is owner or _accepts_end_time(process)):
        return {"time": start, "_end_time": stop}
    return {"time": start}


def _validate_clock_storage(state, process, provider):
    """Check original clock storage before substituting an earlier value."""
    from particula.dynamics.chemistry.statistical import StatisticalChemistry
    from particula.dynamics.condensation.statistical_condensation import (
        _validate_statistical_writer,
    )
    from particula.dynamics.particle_process import MassCondensation
    from particula.execution._nucleation_saturation import _gated_source

    state.particles.validate_representation()
    # These writers inspect all arrays on the box, including 0-D clocks.
    if (
        isinstance(process, MassCondensation)
        and process.condensation_strategy.update_gases
    ) or (
        isinstance(process, StatisticalChemistry)
        and "gas.concentration" in process._process.writes
    ):
        _validate_statistical_writer(state, "gas.concentration")
    if provider is not None and _gated_source(process):
        _validate_statistical_writer(state, "environment.saturation_ratio")


def _same_clock(current, accepted):
    """Compare represented times without rounding either into the other."""
    if type(current) is type(accepted) and type(current) in (float, np.float64):
        return current == accepted
    # NumPy can round a Python scalar to the other operand's precision.
    # item() unwraps integer and 0-D clocks without narrowing longdouble.
    try:
        return (
            np.asarray(current).item().as_integer_ratio()
            == np.asarray(accepted).item().as_integer_ratio()
        )
    except (AttributeError, OverflowError, ValueError):
        # Leave unsupported or nonfinite clocks to native validation.
        return False


def _clock_snapshot(clock):
    """Detach mutable zero-dimensional times without invoking copy hooks."""
    return (
        np.array(clock, copy=True) if isinstance(clock, np.ndarray) else clock
    )


def _cycle_box(box, previous):
    """Reuse the interval only for a continuing box ID and clock."""
    if previous is None or not _same_clock(box.clock, previous[1]):
        return box
    # Two IDs may share the same input box. Isolate the scalar clock
    # while preserving array aliases for the native writer checks.
    staged = StatisticalParticleBox.__new__(StatisticalParticleBox)
    vars(staged).update(vars(box))
    if type(box) is not StatisticalParticleBox:
        # Public fields may be backed by slots or subclass properties.
        for field in fields(StatisticalParticleBox):
            setattr(staged, field.name, getattr(box, field.name))
    staged.clock = previous[0]
    return staged


class _CycleParticles(StatisticalParticleData):
    """Share the caller's arrays for writer checks and stage only box time."""

    def __init__(self, original, boxes):
        # Native leaves validate their inputs. Constructing a new population
        # would also repeat the full packet quadrature.
        self._original = original
        self.boxes = boxes
        self.species = original.species
        self.volume = original.volume
        self.capacity = original.capacity
        self.buffer_capacity = original.buffer_capacity
        self.box_ids = original.box_ids

    def copy(self):
        """Apply shared starts to the native layout's independent template."""
        # Keep the caller's population and box validators on the proposed
        # output, before the native leaf commits gas or particle changes.
        template = self._original.copy()
        for box, staged, original in zip(
            template.boxes, self.boxes, self._original.boxes, strict=True
        ):
            if box is original:
                raise ValueError("particle copy must own independent boxes")
            if staged is not original:
                box.clock = _clock_snapshot(staged.clock)
        return template


def _statistical_cycle_executor(execute_leaf):
    """Share one interval per physical box across native particle steps."""
    from particula.dynamics.chemistry.statistical import StatisticalChemistry
    from particula.execution.cpu_configuration import NATIVE_PROCESSES

    native = (*NATIVE_PROCESSES, StatisticalChemistry)
    clocks = {}

    def execute(state, provider, process, interval, **options):
        particles = state.particles
        # Custom execute methods must see the preceding committed state.
        if not isinstance(particles, StatisticalParticleData) or not any(
            isinstance(process, cls)
            and getattr(process.execute, "__func__", None) is cls.execute
            for cls in native
        ):
            return execute_leaf(state, provider, process, interval, **options)

        candidate = state
        if clocks:
            # Preserve subclass validation and check replaced clock storage
            # before either is hidden by the native view.
            if type(particles) is not StatisticalParticleData or any(
                type(box) is not StatisticalParticleBox
                or type(box.clock) not in (float, int, np.float64)
                for box in particles.boxes
            ):
                _validate_clock_storage(state, process, provider)
            # Keep committed clocks visible to callbacks reading the caller.
            # Only the box tuple is staged. Retain gas, forcing, fields and
            # all array aliases for the native leaf's own transaction.
            candidate = Aerosol.__new__(Aerosol)
            candidate._gas = state.gas
            candidate._environment = state.environment
            candidate._fields = state.fields
            boxes = tuple(
                _cycle_box(box, clocks.get(key))
                for key, box in zip(
                    particles.box_ids, particles.boxes, strict=True
                )
            )
            candidate._particles = _CycleParticles(particles, boxes)
        # Valid 0-D clocks can still be edited through detached input boxes.
        inputs = candidate.particles.boxes
        starts = tuple(_clock_snapshot(box.clock) for box in inputs)
        result = execute_leaf(candidate, provider, process, interval, **options)
        published = candidate.particles.boxes
        if candidate is not state and published is not inputs:
            particles.boxes = published
        for key, start, after in zip(
            particles.box_ids, starts, published, strict=True
        ):
            clocks[key] = start, _clock_snapshot(after.clock)
        return state if result is candidate else result

    return execute


class RunnableSequence:
    """A sequence of Runnable processes executed in order.

    This class maintains a list of processes to be applied sequentially
    to an Aerosol. Each process modifies the Aerosol and passes it along
    to the next in the sequence.

    Attributes:
        - processes : A list of Runnable objects forming the sequence.

    Methods:
        - add_process: Add a Runnable to the sequence.
        - execute: Apply each Runnable in the sequence to an Aerosol.
        - __or__: Chain a new Runnable into this sequence.

    Examples:
        ```py title="Building and running a RunnableSequence"
        sequence = RunnableSequence()
        sequence.add_process(CustomProcess())
        sequence.add_process(AnotherProcess())
        final_aerosol = sequence.execute(aerosol, time_step=2.0)
        ```
    """

    def __init__(self) -> None:
        """Initialize the RunnableSequence.

        Sets up an empty list to hold the sequence of Runnable processes.
        """
        self.processes: list[RunnableABC] = []

    def add_process(self, process: RunnableABC) -> None:
        """Add a Runnable to the sequence.

        Args:
            process: The Runnable to add.

        Examples:
            ```py
            sequence = RunnableSequence()
            sequence.add_process(CustomProcess())
            ```
        """
        self.processes.append(process)

    def _leaf_processes(self):
        """Yield grouped process leaves in execution order."""
        for process in self.processes:
            if isinstance(process, RunnableSequence):
                yield from process._leaf_processes()
            else:
                yield process

    @unqualified
    def execute(
        self,
        aerosol: Aerosol,
        time_step: float,
        sub_steps: int = 1,
        *,
        context=None,
        time: float = 0.0,
    ) -> Aerosol:
        """Execute all processes in the sequence on the given Aerosol.

        Each Runnable in the sequence modifies the Aerosol and passes
        it to the next Runnable until all have been executed. A full cycle is
        performed over each sub-step of the time step. Native statistical
        particle processes share each box's starting clock and advance it
        once per sub-step. Gas-only chemistry leaves particle clocks alone.
        Custom execute methods and callbacks reading the supplied aerosol
        see the preceding committed clocks.
        If a process fails, earlier processes retain their committed state
        and elapsed time.

        Args:
            aerosol: The Aerosol instance to be updated.
            time_step: Total duration in seconds shared by all processes.
            sub_steps: Number of sub-steps to subdivide the time step,
                default 1.
            context (CPUExecutionContext | None): Optional random streams
                for the logical boxes.
            time: Initial scheduler time in seconds. Each statistical box
                retains its own elapsed time across calls.

        Returns:
            - Aerosol : The resulting Aerosol after all processes run.

        Examples:
            ```py title="Executing a RunnableSequence"
            sequence = RunnableSequence()
            final_aerosol = sequence.execute(
                aerosol, time_step=1.0, sub_steps=4
            )
            ```
        """
        from particula._cpu_batch import duration
        from particula.box_process import BoxProcess, validate_time
        from particula.cpu_transfer import CPUTransfer
        from particula.execution._nucleation_saturation import (
            execute_sequence_leaf,
            nucleation_provider,
            refresh_saturation,
        )

        time = validate_time(time)
        processes = tuple(self._leaf_processes())
        names = [
            p.process.name if isinstance(p, CPUTransfer) else p.name
            for p in processes
            if isinstance(p, (BoxProcess, CPUTransfer))
        ]
        if len(names) != len(set(names)):
            raise ValueError("custom process instance names must be unique")
        sub_step_time_step = duration(time_step, sub_steps)
        end = validate_time(time + float(time_step))
        provider = nucleation_provider(processes)
        owner = _gas_budget(processes, aerosol, time)
        if owner is not None:
            owner._budget.check_interval(
                time, end, sub_step_time_step, sub_steps
            )
        # If tqdm is available, wrap the process loop in a progress bar
        loop_iterator = range(sub_steps)
        if AVAILABLE_TQDM and tqdm is not None:
            loop_iterator = tqdm(
                range(sub_steps),
                desc="Executing Runnable",
                mininterval=0.5,
            )
        for substep in loop_iterator:
            start = time + substep * sub_step_time_step
            stop = (
                end
                if substep + 1 == sub_steps
                else time + (substep + 1) * sub_step_time_step
            )
            interval = stop - start if owner is not None else sub_step_time_step
            execute_leaf = execute_sequence_leaf
            for process in processes:
                if (
                    execute_leaf is execute_sequence_leaf
                    and interval
                    and len(processes) > 1
                    and isinstance(
                        getattr(aerosol, "particles", None),
                        StatisticalParticleData,
                    )
                ):
                    execute_leaf = _statistical_cycle_executor(
                        execute_sequence_leaf
                    )
                aerosol = execute_leaf(
                    aerosol,
                    provider,
                    process,
                    interval,
                    **_cycle_options(process, owner, start, stop),
                    **({"context": context} if context is not None else {}),
                )
                if owner is not None:
                    owner._budget.check(aerosol)
            if sub_step_time_step:
                refresh_saturation(aerosol, provider)
        return aerosol

    def prepare(
        self,
        aerosol: Aerosol,
        *,
        time_step: float,
        backend: "Backend | None" = None,
        device: str = "cuda:0",
        root_seed: int = 0,
        logical_box_ids=None,
        process_registry=None,
        condensation_reduction: str = "auto",
        coagulation_work_config=None,
        coagulation_subcycling=None,
        statistical_coupling=None,
        statistical_capacity=None,
        time: float = 0.0,
    ) -> "PreparedOwner":
        """Upload native state once and prepare supported resident GPU physics.

        Args:
            aerosol: Initial native particle, gas and environment state.
            time_step: Fixed duration of each complete process cycle [s].
            backend: Backend.WARP by default; CPU execution uses execute().
            device: Explicit Warp device, default CUDA device zero.
            root_seed: Seed for persistent random streams. In a coupled
                statistical cycle, collisions, binomial loss and ion events
                share one counter per logical box. Fresh preparation resets
                counters, so choose a new seed for an independent segment.
            logical_box_ids: Optional stable identities in physical box order.
            process_registry: Exact-type custom GPU adapter registrations.
            condensation_reduction: Slot summation mode (auto, serial, chunked).
            coagulation_work_config: Coagulation budgets and maximum parallel
                pair-search lanes per box (CoagulationWorkConfig).
            coagulation_subcycling: Optional bounded adaptive policy.
            statistical_coupling: Optional end-of-cycle ions and exchange.
            statistical_capacity: Fixed flank slots per statistical box,
                including vacant slots for births, daughters and transfers.
            time: Absolute initial simulation time [s].

        Returns:
            An owned prepared simulation. Use its context manager or close().
            snapshot() returns detached CPU state for analysis and plotting.

        Raises:
            ValueError: If process physics or state cannot be represented.
            RuntimeError: If the requested runtime/device is unavailable.
        """
        from particula.execution import Backend
        from particula.execution.prepared import prepare_simulation

        return prepare_simulation(
            tuple(self._leaf_processes()),
            aerosol,
            backend=Backend.WARP if backend is None else backend,
            device=device,
            time_step=time_step,
            root_seed=root_seed,
            logical_box_ids=logical_box_ids,
            process_registry=process_registry,
            condensation_reduction=condensation_reduction,
            coagulation_work_config=coagulation_work_config,
            coagulation_subcycling=coagulation_subcycling,
            statistical_coupling=statistical_coupling,
            statistical_capacity=statistical_capacity,
            time=time,
        )

    def resume(
        self,
        checkpoint: "PreparedCheckpoint",
        *,
        backend: "Backend | None" = None,
        device: str | None = None,
        process_registry=None,
        retry_subcycling=None,
    ) -> "PreparedOwner":
        """Resume exact saved state using the same process configuration.

        Args:
            checkpoint: Exact continuation returned by a prepared owner.
            backend: Backend.WARP by default.
            device: Exact checkpoint device by default; migration rejects.
            process_registry: Compatible caller-supplied GPU implementations.
            retry_subcycling: Explicitly relax a saved adaptive coagulation
                policy while retaining the outer timestep and random streams.

        Returns:
            A new owner preserving state, RNG words, timestep and counters.
            Capture is explicit again; native graph handles are never restored.

        Raises:
            ValueError: If configuration, order, schema or device differs, or
                current population cannot be admitted (e.g. unequal Brownian
                counts after a later process injected new particles).
        """
        from particula.execution import Backend
        from particula.execution.prepared_checkpoint import resume_simulation

        return resume_simulation(
            tuple(self._leaf_processes()),
            checkpoint,
            backend=Backend.WARP if backend is None else backend,
            device=device,
            process_registry=process_registry,
            retry_subcycling=retry_subcycling,
        )

    def __or__(self, process: RunnableABC) -> "RunnableSequence":
        """Chain another Runnable into this sequence using the '|' operator.

        Args:
            process: The Runnable to add.

        Returns:
            This sequence with the new Runnable appended.

        Examples:
            ```py
            sequence = RunnableSequence()
            sequence |= CustomProcess()
            # or
            sequence = sequence | AnotherProcess()
            ```
        """
        self.add_process(process)
        return self
