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

import operator
from collections.abc import Mapping
from copy import copy
from types import MemberDescriptorType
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
from particula.particles.bulk_particle_data import BulkLayout, BulkParticleData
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


def _collect_bulk_rate(columns, rate, box, boxes):
    """Copy one mapping immediately, even if a worker reuses its scratch."""
    if not isinstance(rate, Mapping) or not rate:
        raise ValueError("bulk rates require a nonempty mapping")
    if box and tuple(rate) != tuple(columns):
        raise ValueError("bulk rates require identical ordered keys")
    for key, value in rate.items():
        scalar = np.asarray(value)
        if (
            np.ma.isMaskedArray(value)
            or scalar.ndim
            or scalar.dtype.kind not in "iuf"
            or not np.isfinite(scalar)
        ):
            raise ValueError("bulk rates require finite real scalars")
        if not box:
            columns[key] = np.empty(boxes, dtype=np.float64)
        with np.errstate(over="ignore"):
            columns[key][box] = scalar
        if not np.isfinite(columns[key][box]):
            raise ValueError("bulk rate exceeds float64 range")


def _rate_boxes(self, aerosol, observe=None):
    """Evaluate prepared boxes, optionally observing only their rate calls."""
    if not isinstance(aerosol, Aerosol):
        raise TypeError(f"{type(self).__name__} requires a native Aerosol")
    _cpu_batch.validate(aerosol, bulk_layout=self._bulk_layout)
    self._validate_batch(aerosol)
    bulk = self._bulk_layout is not None
    if bulk:
        live = _cpu_batch.bulk_bindings(aerosol)
    candidate = _cpu_batch.detached(aerosol)
    results = []
    columns = {}
    boxes = aerosol.particles.n_boxes
    for box in range(boxes):
        worker = self._box_worker(box, boxes, None)
        state = _cpu_batch.box_view(candidate, box)
        if bulk:
            retained = _cpu_batch.bulk_bindings(state)
        rate = (
            worker._rate_box(state)
            if observe is None
            else observe(worker, state)
        )
        if bulk:
            _cpu_batch.check_bulk_bindings(state, retained)
            _collect_bulk_rate(columns, rate, box, boxes)
        else:
            results.append(rate)
    if bulk:
        _cpu_batch.check_bulk_bindings(aerosol, live)
        return columns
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

    # Direct bulk hooks must opt into one exact storage layout.
    _bulk_layout: BulkLayout | None = None

    def rate(self, aerosol: Aerosol) -> Any:
        """Evaluate detached box hooks and retain a leading box axis.

        A bulk hook returns an ordered mapping of scalar tendencies per
        second. Each key yields a detached float64 vector of shape (B,).
        Other hooks retain their stacked array result.
        """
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

        validate_time(time)
        step = _cpu_batch.duration(time_step, sub_steps)
        maximum = getattr(self, "_maximum_sub_steps", None)
        if maximum is not None and sub_steps > maximum:
            raise ValueError(f"sub_steps must not exceed {maximum}")
        if not isinstance(aerosol, Aerosol):
            raise TypeError(f"{type(self).__name__} requires a native Aerosol")
        writers = _preflight_batch(self, aerosol, context)
        boxes = aerosol.particles.n_boxes
        for _ in range(sub_steps):
            _cpu_batch.validate(aerosol, writers, bulk_layout=self._bulk_layout)
            transaction = None if context is None else context._begin(boxes)
            live = _cpu_batch.bulk_bindings(aerosol)
            candidate = _cpu_batch.detached(aerosol)
            workers = []
            for box in range(boxes):
                worker = self._box_worker(box, boxes, transaction)
                view = _cpu_batch.box_view(candidate, box)
                retained = _cpu_batch.bulk_bindings(view)
                result = worker._advance_box(view, step)
                _cpu_batch.check_bulk_bindings(view, retained)
                if result is not view:
                    raise ValueError(
                        "CPU box hooks must retain aerosol identity"
                    )
                workers.append(worker)
            if step == 0:
                continue
            commit_workers = self._prepare_commit(workers, context is not None)
            _cpu_batch.check_bulk_bindings(aerosol, live)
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

        _cpu_batch.require_layout(aerosol)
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


def _preflight_batch(process, aerosol, context):
    """Admit the layout, writers and context without drawing random numbers."""
    from particula.execution import CPUExecutionContext

    layout = getattr(process, "_bulk_layout", None)
    _cpu_batch.require_layout(aerosol, layout)
    writers = tuple(process._writer_fields(aerosol))
    _cpu_batch.validate(aerosol, writers, bulk_layout=layout)
    process._validate_batch(aerosol)
    boxes = aerosol.particles.n_boxes
    if context is not None:
        if not isinstance(context, CPUExecutionContext):
            raise TypeError("context must be CPUExecutionContext")
        context._begin(boxes)
    if boxes > 1 and process._is_stochastic(aerosol) and context is None:
        raise ValueError("stochastic multi-box execution requires context")
    return writers


def _preflight_bulk_sequence(processes, aerosol, context):
    """Check every bulk leaf before the first one can publish."""
    bulk = isinstance(getattr(aerosol, "particles", None), BulkParticleData)
    for process in processes:
        if bulk:
            _preflight_batch(process, aerosol, context)
        elif getattr(process, "_bulk_layout", None) is not None:
            raise ValueError("bulk process requires bulk_moment storage")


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


def _compare_clocks(left, right, relation):
    """Compare represented times without rounding either into the other."""
    if type(left) is type(right) and type(left) in (float, np.float64):
        return relation(left, right)
    # NumPy promotion can round an integer above 2**53 to its endpoint.
    # Compare exact ratios using Python integers, retaining longdouble bits.
    try:
        left_num, left_den = np.asarray(left).item().as_integer_ratio()
        right_num, right_den = np.asarray(right).item().as_integer_ratio()
    except (AttributeError, OverflowError, ValueError):
        # An unsupported clock cannot establish continuity or advancement.
        return False
    return relation(left_num * right_den, right_num * left_den)


def _clock_snapshot(clock):
    """Detach mutable zero-dimensional times without invoking copy hooks."""
    return (
        np.array(clock, copy=True) if isinstance(clock, np.ndarray) else clock
    )


def _box_slots(particles, accepted):
    """Find initialized Python slots directly holding the accepted tuple."""
    for cls in type(particles).__mro__:
        for slot in vars(cls).values():
            if not isinstance(slot, MemberDescriptorType):
                continue
            if slot.__objclass__ is not cls:
                continue
            try:
                if slot.__get__(particles) is accepted:
                    yield slot
            except AttributeError:
                continue  # Uninitialized slot.


def _publication_rollback(particles, gas):
    """Save gas and the accepted tuple before a custom box publication."""
    # Leave malformed or read-only destinations to native input validation.
    inventory = None
    if isinstance(gas, np.ndarray) and gas.flags.writeable:
        inventory = np.array(gas, copy=True)
    accepted = particles.boxes
    attributes = {
        key: value
        for key, value in vars(particles).items()
        if value is accepted
    }
    slots = tuple(_box_slots(particles, accepted))

    def restore():
        # Even object.__setattr__ invokes a property's publication setter.
        # Restore direct bindings first to avoid re-entering validation.
        vars(particles).update(attributes)
        for slot in slots:
            slot.__set__(particles, accepted)
        if inventory is not None and gas.flags.writeable:
            np.copyto(gas, inventory)
        # Indirect storage belongs to the property. Ask it to restore the
        # accepted tuple once, without walking arbitrary subclass objects.
        if particles.boxes is not accepted:
            particles.boxes = accepted
            if particles.boxes is not accepted:
                raise RuntimeError("box setter did not restore accepted tuple")

    return restore


class _CycleAerosol(Aerosol[StatisticalParticleData]):
    """Snapshot caller clocks before native layout copies can change dtype."""

    def __init__(self, state, accepted):
        # The native leaf validates the caller's actual containers, including
        # all array aliases, and publishes through the caller's box setter.
        self._particles = state.particles
        self._gas = state.gas
        self._environment = state.environment
        self._fields = state.fields
        self.accepted = accepted
        # Leave missing boxes and clocks to the native input checks.
        boxes = self._particles.boxes
        self.clocks = tuple(
            _clock_snapshot(getattr(box, "clock", None))
            for box in (() if boxes is None else boxes)
        )

    def execute_leaf(self, execute, provider, process, interval, options):
        """Keep the current leaf's publication inside its rollback boundary."""
        runner, publish_randomness = _stage_cycle_randomness(process, options)
        # Native writers can debit gas just before a custom setter rejects
        # the new tuple. Ordinary particle storage needs no gas backup.
        particles = self.particles
        rollback = None
        if type(particles) is not StatisticalParticleData:
            rollback = _publication_rollback(particles, self.gas.concentration)
        try:
            result = execute(self, provider, runner, interval, **options)
        except BaseException as error:
            if rollback is not None:
                try:
                    rollback()
                except BaseException as rollback_error:
                    raise error from rollback_error
            raise
        if publish_randomness is not None:
            publish_randomness()
        return result


def _bind_cycle_clocks(aerosol, layout, process):
    """Bind caller clocks to a validated layout and report split ownership."""
    if not isinstance(aerosol, _CycleAerosol):
        return False
    original = aerosol.particles
    template = layout.template
    if type(original) is not StatisticalParticleData or any(
        type(box) is not StatisticalParticleBox for box in original.boxes
    ):
        # Custom copies must never expose a caller box to a numerical write.
        owned = {id(box) for box in template.boxes}
        if len(template.boxes) != len(original.boxes) or any(
            id(box) in owned for box in original.boxes
        ):
            raise ValueError("particle copy must own independent boxes")
        if len(owned) != len(template.boxes):
            # A plain deepcopy preserves aliases between physical box IDs.
            layout.template = StatisticalParticleData.copy(template)
    # The native layout has now validated the population. Looking up IDs
    # earlier can mask its diagnostics for missing or mismatched box IDs.
    layout._cycle_process = process
    layout._cycle_clocks = tuple(
        (
            clock,
            key in aerosol.accepted
            and _compare_clocks(clock, aerosol.accepted[key], operator.eq),
        )
        for key, clock in zip(original.box_ids, aerosol.clocks, strict=True)
    )
    return True


def _cycle_clock(layout, index, elapsed, *, in_place=False):
    """Return a split endpoint, or None for native standalone arithmetic."""
    clocks = getattr(layout, "_cycle_clocks", None)
    if clocks is None:
        return None
    start, continuing = clocks[index]
    if continuing:
        # The first leaf already validated the advance. Preserve the exact
        # current representation, including any equal-time storage change.
        return start
    if in_place:
        # Partial loss uses array casting. Never write through a copy hook.
        updated = _clock_snapshot(start)
        updated += elapsed
    else:
        updated = start + elapsed
    if not np.isfinite(updated) or (
        elapsed > 0 and not _compare_clocks(updated, start, operator.gt)
    ):
        raise ValueError(
            f"statistical {layout._cycle_process} clock cannot advance"
        )
    return updated


def _stage_cycle_randomness(process, options):
    """Keep staggered draws private until the statistical boxes commit."""
    from particula.dynamics.condensation.condensation_strategies import (
        CondensationIsothermalStaggered,
    )
    from particula.execution.cpu_context import CPUExecutionContext

    strategy = getattr(process, "condensation_strategy", None)
    if not isinstance(strategy, CondensationIsothermalStaggered):
        return process, None
    context = options.get("context")
    if isinstance(context, CPUExecutionContext):
        # The inner CPU transaction clones generators before drawing. Give
        # it a private destination for just this process and these box IDs.
        staged = CPUExecutionContext(context.root_seed, context.box_ids)
        for box_id in context.box_ids:
            key = process._namespace, box_id
            if key in context._streams:
                staged._streams[key] = context._streams[key]
        options["context"] = staged
        return process, lambda: context._streams.update(staged._streams)
    if context is None and isinstance(
        strategy.random_state, (np.random.Generator, np.random.RandomState)
    ):
        # Reuse the native worker's detached strategy and publish back into
        # the same caller-owned generator after the outer publication.
        worker = process._box_worker(0, 1, None)

        def publish():
            commit = process._prepare_commit([worker], uses_context=False)
            commit()

        return worker, publish
    return process, None


def _statistical_cycle_executor(execute_leaf):
    """Share one interval per physical box across native particle steps."""
    from particula.dynamics.chemistry.statistical import StatisticalChemistry
    from particula.execution.cpu_configuration import NATIVE_PROCESSES

    native = (*NATIVE_PROCESSES, StatisticalChemistry)
    clocks = {}

    def execute(state, provider, process, interval, **options):
        particles = state.particles
        if not isinstance(particles, StatisticalParticleData) or not any(
            isinstance(process, cls)
            and getattr(process.execute, "__func__", None) is cls.execute
            for cls in native
        ):
            return execute_leaf(state, provider, process, interval, **options)

        candidate = _CycleAerosol(state, clocks)
        result = candidate.execute_leaf(
            execute_leaf, provider, process, interval, options
        )
        for key, box in zip(particles.box_ids, particles.boxes, strict=True):
            clocks[key] = _clock_snapshot(box.clock)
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
        performed over each sub-step of the time step. In a sequence with
        multiple processes, native statistical particle steps share one
        clock advance per box per sub-step. A positive interval must advance
        the clock before the first particle update can commit. Later steps
        preserve the accepted clock unless a process resets it to a new
        value. Gas-only chemistry leaves particle clocks alone. Input
        validators, custom execute methods and callbacks reading the
        supplied aerosol see the preceding committed clocks.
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
        _preflight_bulk_sequence(processes, aerosol, context)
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

        _cpu_batch.require_layout(aerosol)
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
