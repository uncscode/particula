"""Adaptive native gas chemistry over a prescribed-temperature interval."""

import json
from collections.abc import Callable, Sequence
from dataclasses import astuple, dataclass
from math import expm1, isfinite
from numbers import Integral

import numpy as np

from particula._citation_guard import observed_step, unqualified
from particula.box_process import BoxProcess
from particula.dynamics.chemistry._citations import record_rates
from particula.dynamics.chemistry.binding import (
    BoundMechanism,
    _PhotolysisKinetics,
)
from particula.execution import ode as _ode
from particula.execution.ode import AdaptiveSolver, ODEProblem, StepStatistics


def _control(value, name):
    """Reject nonnumeric controls and nonzero inputs lost to rounding."""
    if np.ma.is_masked(value):
        raise ValueError(f"{name} cannot be masked")
    if type(value) is int:
        # NumPy otherwise infers object dtype above its integer range.
        try:
            value = float(value)
        except OverflowError as exc:
            raise ValueError(f"{name} outside numeric range") from exc
    raw = np.asarray(value)
    if raw.ndim or raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a real scalar")
    scalar = raw[()]
    if (
        not np.isfinite(scalar)
        or scalar < 0
        or (scalar == 0 and name != "rtol")
    ):
        domain = "nonnegative" if name == "rtol" else "positive"
        raise ValueError(f"{name} must be finite and {domain}")
    result = float(scalar)
    if not isfinite(result) or (scalar != 0 and result == 0):
        raise ValueError(f"{name} outside numeric range")
    return result


@dataclass(frozen=True)
class ChemistrySolver:
    """Per-interval adaptive controls shared by NumPy and resident execution.

    Absolute tolerance is in mol/m³ of air. A tuple follows normalized
    mechanism species order. The trial budget counts all accepted and
    rejected trials in one box during one process interval.
    """

    method: str = "rk23"
    rtol: float = 1e-7
    atol: float | tuple[float, ...] = 1e-14
    first_step: float = 1e-3
    min_step: float = 1e-14
    max_step: float = 1.0
    max_trials: int = 100_000

    def __post_init__(self):
        """Validate tolerances and positive finite timestep limits."""
        if not isinstance(self.method, str) or self.method not in (
            "rk23",
            "ros3",
        ):
            raise ValueError("gas chemistry method must be rk23 or ros3")
        for name in ("rtol", "first_step", "min_step", "max_step"):
            object.__setattr__(self, name, _control(getattr(self, name), name))
        # Validate before array conversion can promote mixed sequences
        # or expose the backing data of a masked scalar.
        atol = (
            np.asarray(self.atol)
            if isinstance(self.atol, memoryview)
            else self.atol
        )
        if (
            isinstance(atol, Sequence)
            and not isinstance(atol, (str, bytes, bytearray))
        ) or (isinstance(atol, np.ndarray) and atol.ndim == 1):
            if not len(atol):
                raise ValueError("atol requires a scalar or nonempty vector")
            atol = tuple(_control(entry, "atol") for entry in atol)
        else:
            atol = _control(atol, "atol")
        object.__setattr__(self, "atol", atol)
        if not self.min_step <= self.first_step <= self.max_step:
            raise ValueError("require 0 < min_step <= first_step <= max_step")
        if type(self.max_trials) is not int or self.max_trials < 1:
            raise ValueError("max_trials must be a positive integer")


_DEFAULT_SOLVER = ChemistrySolver()


def _solver(solver_type, problem, state, settings):
    return solver_type(
        problem,
        state,
        method=settings.method,
        rtol=settings.rtol,
        atol=settings.atol,
        first_step=settings.first_step,
        min_step=settings.min_step,
        max_step=settings.max_step,
        max_trials=settings.max_trials,
    )


# Internal accepted steps can still be discarded by the enclosing box.
@unqualified
def _integrate_problem(
    problem, state, duration, settings, label, *, compensate_from=None
):
    """Apply one trial budget across the full interval."""
    solver_type = (
        _GasBoxSolver if compensate_from is not None else AdaptiveSolver
    )
    ode = _solver(solver_type, problem, state, settings)
    if compensate_from is not None:
        ode._carry_start = compensate_from
    ode._guard_midpoint = True
    _advance(ode, duration, settings, label)
    return ode.state, ode.statistics


def _advance(ode, duration, settings, label):
    """Count rejected and accepted trials across all segment boundaries."""
    while ode.time < duration:
        remaining = (
            settings.max_trials
            - ode.statistics.accepted
            - ode.statistics.rejected
        )
        if remaining <= 0:
            raise RuntimeError(f"{label} trial budget exceeded")
        ode.max_trials = remaining
        ode.step(duration)


class _GasBoxSolver(AdaptiveSolver):
    """Keep sub-ulp changes in coupled RK23 inventories and extents."""

    _carry: float | np.ndarray = 0.0
    _carry_start = 0

    def _rk23_candidate(self, y, increment):
        # TwoSum (Knuth, TAOCP §4.2.2) recovers the signed rounding error
        # even if a product increment is larger than the stored inventory.
        delta = increment + self._carry
        candidate = y + delta
        added = candidate - y
        self._trial_carry = (y - (candidate - added)) + (delta - added)
        if self._carry_start:
            # Bulk reactions without uptake leave the gas update unchanged.
            self._trial_carry[: self._carry_start] = 0.0
        return candidate

    def step(self, bound):
        """Commit roundoff only for a successful, nonempty RK23 step."""
        start = self.time
        end = super().step(bound)
        if end > start:
            self._carry = self._trial_carry
        return end


class _NetworkSolver(_GasBoxSolver):
    """Check the coupled RK23 increment against the explicit midpoint rule."""

    def _rk23_candidate(self, y, increment):
        # Compare increments before adding the carried inventory roundoff.
        self._increment = increment
        return super()._rk23_candidate(y, increment)

    def _rk23(self, t, y, h, *, end=None):
        candidate, error = super()._rk23(t, y, h, end=end)
        # The embedded pair can agree exactly at one relaxation lifetime.
        # Reuse the second RK stage's formula for an independent estimate.
        # Interpolating from the endpoint slope can give negative midpoints
        # for downstream species whose first nonzero derivative is stage four.
        midpoint = y + h * self._rate(t, y) / 2
        defect = self._increment - h * self._rate(t + h / 2, midpoint)
        return candidate, np.maximum(np.abs(error), np.abs(defect))


class _FirstOrderSolver(_GasBoxSolver):
    """Check RK23 against the local dose on each isolated first-order trial."""

    frequency: Callable[[float], float]
    reactant: int

    def _rk23_candidate(self, y, increment):
        # Compare the trial extent before adding any carried roundoff.
        self._trial_extent = increment[-1]
        return super()._rk23_candidate(y, increment)

    def _rk23(self, t, y, h, *, end=None):
        candidate, error = super()._rk23(t, y, h, end=end)
        # The embedded error cancels at k*h = 1 for constant decay and
        # can vanish on ramps. Each segment has constant or affine rate.
        a = self.frequency(t)
        b = self.frequency(t + h if end is None else end)
        dose = h * (min(a, b) + abs(b - a) / 2)
        exact = -y[self.reactant] * expm1(-dose)
        # Unit stoichiometry makes the extent defect a bound for each
        # gas, including maintained O2. Keep the RK candidate.
        defect = abs(self._trial_extent - exact)
        return candidate, np.maximum(np.abs(error), defect)


def _integrate_gas_extents(
    kinetics,
    initial,
    fixed,
    duration,
    solver,
    *,
    segments,
    extents,
    carry,
    decay,
):
    """Co-integrate gas and extents in mol/m³ with optional stage targets.

    Each segment starts a fresh controller. Cumulative extents and the
    accepted rounding errors survive knots and checkpoint continuation.
    Targets affect the rate only, never the trial inventory or its carry.
    """
    net = kinetics.net.copy()
    net[fixed] = 0
    width = initial.size
    state = np.concatenate((initial, extents))
    stats = StepStatistics()
    if segments is None:
        segments = [(duration, None, None)]

    for span, targets, frequency in segments:
        problem = _extent_problem(kinetics, net, width, targets, frequency)
        if isinstance(kinetics, _PhotolysisKinetics):
            ode = _solver(_FirstOrderSolver, problem, state, solver)
            ode.frequency = frequency
            ode.reactant = kinetics.reactant
        elif frequency is not None:
            ode = _solver(_NetworkSolver, problem, state, solver)
        elif decay is not None:
            ode = _solver(_FirstOrderSolver, problem, state, solver)
            ode.reactant = decay[0]
            ode.frequency = lambda _: decay[1]
        else:
            ode = _solver(_GasBoxSolver, problem, state, solver)
            # The specialized solvers above already check their increments
            # against exact decay or the full explicit midpoint estimate.
            ode._guard_midpoint = True
        ode.statistics = stats
        ode._carry = carry
        _advance(ode, span, solver, "gas box")
        state, carry = ode.state, ode._carry
    return state[:width], state[width:], stats, carry


def _extent_problem(kinetics, net, width, targets, frequency):
    """Evaluate the rate at the RK stage, keeping targets off the inventory."""

    def rate(time, trial):
        concentrations = trial[:width]
        if targets is not None:
            concentrations = concentrations.copy()
            targets(time, concentrations)
        if frequency is None:
            flux = kinetics.extent_rates(concentrations)
        else:
            flux = kinetics.extent_rates(concentrations, frequency(time))
        return np.concatenate((net @ flux, flux))

    return ODEProblem(rate, lambda y: bool((y >= 0).all()))


# Save the actual entry points, including any internal solver guards,
# before a direct call can trigger the lazy import of CPU citation support.
_NATIVE_PROBLEM = _integrate_problem
_NATIVE_EXTENTS = _integrate_gas_extents
_NATIVE_EXTENT_PROBLEM = _extent_problem
_NATIVE_SOLVER = _solver
_NATIVE_ADVANCE = _advance
_NATIVE_ODE = ODEProblem
_NATIVE_ADAPTIVE = AdaptiveSolver
_NATIVE_STAGE = _ode._rk23_stages
_NATIVE_BASE = {
    name: vars(AdaptiveSolver)[name] for name in ("step", "_trial", "_rate")
}
_NATIVE_RK = {"_rk23": AdaptiveSolver._rk23}
_NATIVE_ROS = {
    "_ros3": AdaptiveSolver._ros3,
    "_linearize": AdaptiveSolver._linearize,
}
_NATIVE_BUDGET_SOLVERS = {
    cls.__name__: (
        cls,
        {
            name: vars(cls).get(name)
            for name in ("step", "_trial", "_rate", "_rk23", "_rk23_candidate")
        },
    )
    for cls in (_GasBoxSolver, _NetworkSolver, _FirstOrderSolver)
}


class GasChemistry(BoxProcess):
    """Advance bound gas concentrations in kg/m³ with staged box updates.

    Temperature is prescribed and constant within each process interval.
    E3SM host rates use total pressure (Pa) at each interval and require
    freely evolving gases. Falloff, supplied photolysis and prescribed gases
    enable the closed budget fields automatically. All budget modes use
    scalar-atol CPU RK23. Photolysis requires freely evolving gases and
    one supplied branch per custom network or an isolated catalog lock.
    Locked species corrections require an isolated CPU budget.
    Locked excess O2 channels require an isolated CPU budget with all
    other gases evolving freely. Only O2 may be prescribed in these cases.
    Call initialize_budget once on the native aerosol for those modes. Its
    fields carry accepted extents and roundoff across calls and checkpoints.
    """

    _namespace = "gas_chemistry"
    _bound: BoundMechanism

    def __init__(
        self,
        bound: BoundMechanism,
        solver: ChemistrySolver = _DEFAULT_SOLVER,
        *,
        name="chemistry",
        prescribed=(),
        forcing=None,
        photolysis=None,
        track_budget=False,
    ):
        """Bind a gas process without retaining any evolving box state.

        Args:
            bound: Mechanism bound to the ordered native gas columns.
            solver: Adaptive interval controls.
            name: Unique process name in the sequence.
            prescribed: List or tuple of bound gas column names to maintain
                at their concentrations when the budget is initialized.
            forcing: Absolute concentrations as a particula.gas-targets/1
                mapping or JSON path. Targets use elapsed simulation seconds.
                Optional origin_utc labels time zero and must match on resume.
            photolysis: A particula.photolysis/1 mapping for one custom
                network reaction, keyed by its exact channel ID. Frequencies
                include branching and use elapsed simulation seconds.
            track_budget: Track closed chemistry too. Prescribed gases,
                falloff and supplied photolysis require complete
                elemental compositions.
        """
        if not isinstance(bound, BoundMechanism) or not isinstance(
            solver, ChemistrySolver
        ):
            raise TypeError("expected a bound mechanism and ChemistrySolver")
        if isinstance(solver.atol, tuple) and len(solver.atol) != len(
            bound.indices
        ):
            raise ValueError("per-species atol must match the mechanism")
        self.bound = bound
        self.solver = solver
        self._budget = None
        if type(track_budget) is not bool:
            raise TypeError("track_budget must be boolean")
        maintained = (
            forcing is not None
            or not isinstance(prescribed, (list, tuple))
            or bool(prescribed)
        )
        if bound.requires_photolysis:
            if maintained:
                raise ValueError("photolysis requires freely evolving gases")
            track_budget = True
        if bound.requires_pressure:
            if maintained:
                raise ValueError(
                    "E3SM host rates require freely evolving gases"
                )
            track_budget = True
        if (
            track_budget
            or photolysis is not None
            or maintained
            or bound.requires_excess_oxygen
            or bound.requires_species_lock
        ):
            from particula.dynamics.chemistry.gas_budget import _GasBudget

            if solver.method != "rk23" or isinstance(solver.atol, tuple):
                raise ValueError("gas budget requires rk23 with scalar atol")
            self._budget = _GasBudget(
                self, name, prescribed, forcing, photolysis
            )
        fields = (
            tuple(spec.name for spec in self._budget.specs)
            if self._budget
            else ()
        )
        super().__init__(
            name=name,
            extension_id="particula.gas_chemistry",
            reads=("gas.concentration", "environment.temperature")
            + (("environment.pressure",) if bound.requires_pressure else ())
            + (("particles.volume", *fields) if fields else ()),
            writes=("gas.concentration", *fields),
            parameters=self.configuration(),
        )

    @property
    def bound(self):
        """Return the binding used to compile the process and its schedules."""
        return self._bound

    @bound.setter
    def bound(self, value):
        if hasattr(self, "_bound") and (
            self._bound.requires_pressure or value.requires_pressure
        ):
            raise ValueError("rebuild the process to change E3SM binding")
        if hasattr(self, "_bound") and (
            self._bound.requires_photolysis or value.requires_photolysis
        ):
            raise ValueError("rebuild the process to change photolysis binding")
        if hasattr(self, "_bound") and (
            self._bound.requires_excess_oxygen or value.requires_excess_oxygen
        ):
            raise ValueError("rebuild the process to change excess O2 binding")
        if hasattr(self, "_bound") and (
            self._bound.requires_species_lock or value.requires_species_lock
        ):
            raise ValueError("rebuild the process to change species correction")
        value._check_catalog_binding()
        # The budget retains the original catalog identity and O2 policy.
        if (
            getattr(self, "_budget", None) is not None
            and self._bound.catalog_record != value.catalog_record
        ):
            raise ValueError("rebuild the process to change catalog binding")
        self._bound = value

    def configuration(self):
        """Return native mechanism, binding and solver identity for restart."""
        return (
            json.dumps(
                self.bound.mechanism.to_dict(),
                sort_keys=True,
                separators=(",", ":"),
            ),
            self.bound.gas_names,
            self.bound.indices,
            self.bound.molar_masses,
            astuple(self.solver),
        ) + ((self._budget.identity,) if self._budget else ())

    def initialize_budget(self, aerosol, *, time=0.0):
        """Register transactional fields on a fresh native aerosol.

        Args:
            aerosol: State with finite nonnegative gas densities in kg/m³
                and constant positive represented volumes in m³. At time
                zero, every box using a catalog binding must match the bound
                gas densities, temperature (K) and pressure (Pa) at this call.
            time: Accepted starting time in seconds. A supplied history must
                already match the gas at this instant. No past dose is added.
        """
        from particula import _cpu_batch
        from particula.box_process import validate_time

        if self._budget is None:
            raise ValueError("enable track_budget or supply prescribed gases")
        _cpu_batch.validate(aerosol)
        self.validate(aerosol)
        if self._budget.excess_oxygen:
            self._budget.check_isolated(aerosol, initial=True)
        self._budget.initialize(aerosol, self.bound, validate_time(time))

    def report(self, aerosol, *, box=0):
        """Return a detached JSON-compatible budget for one native box.

        Args:
            aerosol: Accepted state or simulation snapshot with budget fields.
            box: Zero-based index in storage order.

        Returns:
            Cumulative extents, signed replacement, target change and other
            writers' contributions in mol and kg per m³ air and per box.
            Positive exchange enters the gas. Exposure uses mol s/m³. Work
            statistics describe only the last accepted process substep.
        """
        from particula import _cpu_batch
        from particula.dynamics.chemistry.catalog.closed_box import (
            IncompatibleBoxInputError,
        )

        if self._budget is None:
            raise ValueError("gas chemistry has no budget")
        if isinstance(box, (bool, np.bool_, np.timedelta64)) or not isinstance(
            box, Integral
        ):
            raise TypeError("box must be a non-boolean integer")
        _cpu_batch.validate(aerosol)
        if not 0 <= int(box) < aerosol.particles.n_boxes:
            raise ValueError("box index outside native batch")
        self.validate(aerosol)
        self._budget.check(aerosol)
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                return self._budget.report(self, aerosol, int(box))
        except ArithmeticError as exc:
            raise IncompatibleBoxInputError(
                "gas budget", "outside numeric range"
            ) from exc

    def _require_closed(self):
        if self._budget is not None:
            raise NotImplementedError("gas budgets require native CPU execute")

    def validate(self, aerosol):
        """Check bound layout, temperature and all reported gas densities."""
        if self._budget is not None and self.parameters != self.configuration():
            raise ValueError(
                "gas budget configuration changed, rebuild the process"
            )
        self.bound.validate(aerosol.gas)
        state = aerosol.gas.concentration
        if self._budget is None:
            state = state[:, self.bound.indices]
        temp = aerosol.environment.temperature
        if self.bound.requires_pressure:
            from particula.dynamics.chemistry.catalog.closed_box import (
                _validate_eam_bath,
            )

            _validate_eam_bath(self.bound, aerosol.gas, aerosol.environment)
        if not np.all(np.isfinite(state) & (state >= 0)):
            raise ValueError(
                "chemistry needs finite nonnegative concentrations"
            )
        if not np.all(np.isfinite(temp) & (temp > 0)):
            raise ValueError("chemistry needs finite positive temperatures")

    def integrate(self, state, temperature, duration):
        """Advance mol/m³ for one interval and return solver statistics."""
        self._require_closed()
        bound = self.bound
        kinetics = bound._kinetics(temperature)
        settings = self.solver
        problem = ODEProblem(
            kinetics.rate,
            lambda y: bool((y >= 0).all()),
            kinetics.jacobian,
            lambda t, y: np.zeros_like(y),
        )
        result, stats = _integrate_problem(
            problem, state, duration, settings, "gas chemistry"
        )
        record_rates(self, bound, stats)
        return result, stats

    def advance(self, aerosol, *, time, time_step, context):
        """Convert bound columns to molar units and publish accepted mass."""
        if self._budget is not None:
            from particula.dynamics.chemistry.catalog.closed_box import (
                IncompatibleBoxInputError,
            )

            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    self._budget.advance(self, aerosol, time, context.end_time)
            except ArithmeticError as exc:
                raise IncompatibleBoxInputError(
                    "gas budget", "outside numeric range"
                ) from exc
            return
        self._advance_gas_row(
            aerosol.gas.concentration[0],
            aerosol.environment.temperature[0],
            time_step,
        )

    def _advance_gas_row(self, gas, temperature, time_step):
        """Update one staged concentration vector (kg/m³) at fixed temperature.

        Args:
            gas: Writable full gas concentration row in simulation order.
            temperature: Box temperature in K.
            time_step: Duration in seconds.
        """
        idx = np.asarray(self.bound.indices)
        initial = gas[idx] / self.bound.molar_masses
        state, _ = self.integrate(
            initial,
            temperature,
            time_step,
        )
        changed = (state != initial) & np.any(self.bound.stoichiometry, axis=0)
        gas[idx[changed]] = (
            state[changed] * np.asarray(self.bound.molar_masses)[changed]
        )

    def execute(
        self,
        aerosol,
        time_step,
        sub_steps=1,
        *,
        context=None,
        time=0.0,
        _end_time=None,
    ):
        """Run gas kinetics without projecting a statistical particle packet.

        Args:
            aerosol: Native state with gas concentrations in kg/m³.
            time_step: Total physical duration in seconds.
            sub_steps: Number of equal intervals.
            context: Optional native CPU execution context.
            time: Starting physical time in seconds.

        Returns:
            The original aerosol with successful gas substeps published.
        """
        # Schedulers inspect execute without following decorators. Keep its
        # exact endpoint explicit even while collecting a direct result.
        return self._execute_gas(
            aerosol, time_step, sub_steps, context, time, _end_time
        )

    @observed_step
    def _execute_gas(
        self, aerosol, time_step, sub_steps, context, time, _end_time
    ):
        from particula.particles.statistical_particle_data import (
            StatisticalParticleData,
        )

        if not isinstance(
            getattr(aerosol, "particles", None), StatisticalParticleData
        ):
            if self._budget is not None:
                from particula._cpu_batch import duration
                from particula.box_process import validate_time

                start = validate_time(time)
                self._budget.check(aerosol, start)
                dt = duration(time_step, sub_steps)
                end = (
                    start + float(time_step) if _end_time is None else _end_time
                )
                self._budget.check_interval(start, end, dt, sub_steps)
            return super().execute(
                aerosol,
                time_step,
                sub_steps,
                context=context,
                time=time,
                _end_time=_end_time,
            )
        self._require_closed()
        from particula import _cpu_batch
        from particula.box_process import validate_time
        from particula.dynamics.chemistry.statistical import _validate_state
        from particula.dynamics.condensation.statistical_condensation import (
            _validate_gas_writer,
        )
        from particula.execution import CPUExecutionContext

        if type(self) is not GasChemistry:
            raise NotImplementedError(
                "statistical gas chemistry requires GasChemistry"
            )
        duration = _cpu_batch.duration(time_step, sub_steps)
        validate_time(validate_time(time) + float(time_step))
        _validate_state(aerosol)
        _validate_gas_writer(aerosol)
        self.validate(aerosol)
        if context is not None:
            if not isinstance(context, CPUExecutionContext):
                raise TypeError("context must be CPUExecutionContext")
            context._begin(aerosol.particles.n_boxes)
        if duration == 0:
            return aerosol
        staged = aerosol.gas.concentration.copy()
        for _ in range(sub_steps):
            for row, temperature in zip(
                staged, aerosol.environment.temperature, strict=True
            ):
                self._advance_gas_row(row, temperature, duration)
            if not np.isfinite(staged).all() or np.any(staged < 0):
                raise ValueError("invalid gas chemistry result")
            np.copyto(aerosol.gas.concentration, staged)
        return aerosol


_NATIVE_BOX_EXECUTE = BoxProcess.execute
_NATIVE_BOX_HOOKS = {
    "_box_substep_observations": BoxProcess._box_substep_observations,
}
_NATIVE_EXECUTE = GasChemistry.execute
_NATIVE_GAS_HOOKS = {
    name: vars(GasChemistry)[name]
    for name in ("execute", "_execute_gas", "validate", "advance", "bound")
}
_NATIVE_CLOSED_HOOKS = {
    name: vars(GasChemistry)[name] for name in ("_advance_gas_row", "integrate")
}
