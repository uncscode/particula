"""Native CPU condensation as explicitly declared continuous mass rates.

The owner detaches initial state and process configuration. Trial coordinates
are scaled per-particle kg and gas kg/m3, with independent absolute tolerances.
Full species maps, resolved counts/volume and PDF quadrature remain native.
This path integrates isothermal rates, not inventory-limited finite-step maps.
"""

from collections.abc import Sequence
from copy import copy, deepcopy

import numpy as np

from particula import _cpu_batch
from particula._citation_guard import seen_marks, unqualified
from particula.aerosol import Aerosol
from particula.citations._collection import note_gap
from particula.dynamics.condensation.condensation_strategies import (
    CondensationIsothermal,
    CondensationIsothermalStaggered,
    _native_gas_pressures,
    _native_pure_pressures,
)
from particula.dynamics.condensation.species_mapping import (
    condensation_population_weights,
    validate_condensation_state,
)
from particula.execution.forcing import _EnvironmentSegment, forcing_interval
from particula.execution.ode import AdaptiveSolver, ODEProblem, TrialDomainError
from particula.particles import StatisticalParticleData
from particula.util.constants import GAS_CONSTANT


class _PartialPressureError(Exception):
    """Carry the original failure past the activity retry handler."""


class _AdaptivePressureLaw:
    """Let native validation check the final partial pressure of a trial."""

    def __init__(self, law, retry_types):
        self._law = law
        self._retry_types = retry_types

    def pure_vapor_pressure(self, temperature):
        return self._law.pure_vapor_pressure(temperature)

    def partial_pressure(self, **kwargs):
        try:
            return self._evaluate(kwargs)
        except self._retry_types as error:
            # The same exception type may mean a retry only for activity.
            raise _PartialPressureError from error

    def _evaluate(self, kwargs):
        # NumPy evaluates both branches of a guard such as np.where.
        # Let the law finish before native validation checks its result.
        try:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                # Narrow wider returns here too. Overflow during conversion
                # must reach the same finite check as a returned infinity.
                pressure = np.asarray(
                    self._law.partial_pressure(**kwargs), dtype=np.float64
                )
        except (FloatingPointError, ZeroDivisionError, OverflowError) as error:
            raise ValueError("undefined partial gas pressure") from error
        # Native validation checks the assembled gas row. Only precheck
        # individual returns when a blanket activity retry would mask it.
        if issubclass(ValueError, self._retry_types):
            if pressure.shape != np.shape(kwargs["concentration"]):
                raise ValueError("partial pressure must follow full gas order")
            if not np.isfinite(pressure).all():
                raise ValueError("partial gas pressure must be finite")
        return pressure


def _adaptive_vapor(vapor, retry_types=()):
    """Preserve scalar per-gas dispatch and full-vector pressure laws."""
    if vapor is None:
        return None
    if isinstance(vapor, Sequence):
        return tuple(_AdaptivePressureLaw(law, retry_types) for law in vapor)
    return _AdaptivePressureLaw(vapor, retry_types)


class CondensationODE:
    """Own detached native state and one shared deterministic CPU controller.

    particle_atol is per-particle kg; gas_atol is kg/m3. Both accept scalars or
    their full native array shape. rtol is dimensionless. All boxes share one
    accepted clock and a maximum component error, so no small box/species can
    be hidden in an average. Forcing, if supplied, is a pure function of time
    returning (temperature[K], pressure[Pa]), each scalar or one value per box.
    EnvironmentForcing tables impose knot boundaries; opaque discontinuous
    callbacks require explicit run boundaries. Full evaporation of an
    active slot is a domain boundary; unsupported crossings fail at min_step.

    Statistical particles use physical number-weighted nodes on each mass
    flank. The controller measures mass error at each mapped node; snapshots
    reconstruct the deformed distribution from accepted node coordinates.
    """

    @unqualified
    def __init__(  # noqa: C901
        self,
        aerosol,
        strategy,
        *,
        particle_atol=1e-24,
        gas_atol=1e-12,
        rtol=1e-5,
        time=0.0,
        method="rk23",
        forcing=None,
        dynamic_viscosity=None,
        statistical_water_index=None,
        statistical_flank_intervals=1,
        algorithm_mode="optimized",
        **controls,
    ):
        """Validate physics and construct scaled continuous coordinates.

        Args:
            aerosol: Native aerosol with resolved, sectional or statistical
                particle storage.
            strategy: Isothermal native condensation strategy. Staggered
                strategies provide their continuous transfer rate.
            particle_atol: Absolute error tolerance per member (kg), scalar
                or the physical node mass array shape.
            gas_atol: Absolute gas tolerance (kg/m³), scalar or gas array shape.
            rtol: Dimensionless relative error tolerance.
            time: Initial absolute integration time (s).
            method: Adaptive RK23, ROS2 or ROS3 method, specified in lowercase.
            forcing: Optional absolute-time temperature and pressure forcing.
            dynamic_viscosity: Optional viscosity (Pa s), scalar or per box.
                Selects the legacy viscosity path, which can exceed the
                collision limit. Omit for each vapor’s diffusion path.
            statistical_water_index: Material lane of liquid water in the
                statistical solver. The default puts water after dry materials.
            statistical_flank_intervals: Minimum number of integration
                intervals per statistical mass-triangle flank.
            algorithm_mode: Implementation mode: ``"optimized"`` (default,
                vectorized NumPy gather/scatter, workspace reuse, fast
                validated rate evaluation, and vectorized sparse Jacobian) or
                ``"reference"`` (literal implementation for auditing and A/B
                verification).
            **controls: AdaptiveSolver step sizes (s) and trial budget.
        """
        if not isinstance(algorithm_mode, str) or algorithm_mode not in (
            "optimized",
            "reference",
        ):
            raise ValueError(
                "algorithm_mode must be 'optimized' or 'reference'"
            )
        self.algorithm_mode = algorithm_mode
        if type(strategy) not in (
            CondensationIsothermal,
            CondensationIsothermalStaggered,
        ):
            raise TypeError(
                "continuous condensation supports isothermal strategies only"
            )
        self._statistical_layout = None
        if isinstance(aerosol, Aerosol) and isinstance(
            aerosol.particles, StatisticalParticleData
        ):
            from particula.dynamics.condensation import (
                statistical_condensation,
            )

            self._statistical_layout, aerosol = (
                statistical_condensation.get_adaptive_node_aerosol(
                    aerosol,
                    strategy,
                    water_index=statistical_water_index,
                    flank_intervals=statistical_flank_intervals,
                )
            )
        _cpu_batch.validate(aerosol)
        _cpu_batch.require_no_gas_budget(aerosol)
        self._base = _cpu_batch.detached(aerosol)
        self._strategy = deepcopy(strategy)

        self._linear_strategy = self._strategy
        activity = self._strategy.activity_strategy
        if (
            method == "ros3"
            and getattr(activity, "evaluation", None) == "hybrid"
        ):
            direct = getattr(activity, "direct_for_linearization", None)
            if not callable(direct):
                raise ValueError(
                    "hybrid ROS3 requires a direct linearization provider"
                )
            self._linear_strategy = copy(self._strategy)
            self._linear_strategy.activity_strategy = direct()
        self._forcing = forcing
        self._viscosity = (
            None
            if dynamic_viscosity is None
            else self._tolerances(
                dynamic_viscosity,
                (aerosol.particles.n_boxes,),
                "dynamic_viscosity",
            ).copy()
        )
        self._shape = aerosol.particles.masses.shape
        mass_indices: list[tuple[int, int, int]] = []
        gas_indices: list[tuple[int, int]] = []
        self._maps = []
        self._weights = []
        for box in range(aerosol.particles.n_boxes):
            state = _cpu_batch.box_view(self._base, box)
            sources, targets = validate_condensation_state(
                state.particles,
                state.gas,
                self._strategy.species_map,
                float(state.environment.temperature[0]),
                float(state.environment.pressure[0]),
                self._strategy.skip_partitioning_indices,
            )
            self._maps.append(tuple(zip(sources, targets, strict=True)))
            self._weights.append(
                condensation_population_weights(state.particles)
            )
            active = np.flatnonzero(state.particles.population[0] > 0)
            for slot in active:
                for target in targets:
                    mass_indices.append((box, slot, int(target)))
            if self._strategy.update_gases:
                gas_indices.extend((box, int(source)) for source in sources)
        if not mass_indices:
            raise ValueError(
                "continuous condensation requires an active mapped population"
            )
        self._mass_indices = tuple(mass_indices)
        self._gas_indices = tuple(gas_indices)
        self._mass_count = len(self._mass_indices)
        self._mass_b = np.array(
            [b for b, _, _ in self._mass_indices], dtype=np.intp
        )
        self._mass_n = np.array(
            [n for _, n, _ in self._mass_indices], dtype=np.intp
        )
        self._mass_t = np.array(
            [t for _, _, t in self._mass_indices], dtype=np.intp
        )
        self._gas_b = np.array([b for b, _ in self._gas_indices], dtype=np.intp)
        self._gas_s = np.array([s for _, s in self._gas_indices], dtype=np.intp)
        self._active_mask = self._base.particles.population > 0
        self._work_masses = self._base.particles.masses.copy()
        self._work_gas = self._base.gas.concentration.copy()
        self._work_mass_rate = np.zeros_like(self._work_masses)
        self._work_gas_rate = np.zeros_like(self._work_gas)
        self._fast_plan = None
        self._fast_linear_plan = None
        self._ode_batched_meta = None
        if self.algorithm_mode == "optimized":
            from particula.dynamics.condensation._optimized_cpu import (
                _can_batch_multibox_cpu,
                build_fast_cpu_plan,
                supports_fast_cpu_condensation,
            )

            if supports_fast_cpu_condensation(self._strategy, self._base):
                self._fast_plan = build_fast_cpu_plan(
                    self._strategy,
                    self._base,
                    self._viscosity,
                    forced=forcing is not None,
                )
                if _can_batch_multibox_cpu(self._fast_plan):
                    self._ode_batched_meta = (
                        np.array(
                            [bp.temperature for bp in self._fast_plan.boxes],
                            dtype=np.float64,
                        ),
                        np.array(
                            [bp.pressure for bp in self._fast_plan.boxes],
                            dtype=np.float64,
                        ),
                        np.array(
                            [bp.vapor_paths for bp in self._fast_plan.boxes],
                            dtype=np.float64,
                        ),
                        None
                        if forcing is not None
                        else np.stack(
                            [bp.pure_vp for bp in self._fast_plan.boxes],
                            axis=0,
                        ),
                        np.stack(self._weights, axis=0),
                    )
            if self._linear_strategy is self._strategy:
                self._fast_linear_plan = self._fast_plan
            elif supports_fast_cpu_condensation(
                self._linear_strategy, self._base
            ):
                self._fast_linear_plan = build_fast_cpu_plan(
                    self._linear_strategy,
                    self._base,
                    self._viscosity,
                    forced=forcing is not None,
                )
        values = self._pack(self._base)
        # Initial slot mass scales empty material lanes too.
        mass_scale = [
            self._base.particles.masses[b, n].sum()
            for b, n, _ in self._mass_indices
        ]
        gas_scale = [
            max(self._base.gas.concentration[b, g], 1e-12)
            for b, g in self._gas_indices
        ]
        self._scale = np.array(mass_scale + gas_scale)
        self._initial_physical = values.copy()
        self._initial_scaled = values / self._scale
        mass_tol = self._tolerances(particle_atol, self._shape, "particle_atol")
        gas_tol = self._tolerances(
            gas_atol, self._base.gas.concentration.shape, "gas_atol"
        )
        tolerance = np.array(
            [mass_tol[index] for index in self._mass_indices]
            + [gas_tol[index] for index in self._gas_indices]
        )
        linear_solver = None
        if self.algorithm_mode == "optimized" and method in ("ros2", "ros3"):
            from particula.execution._condensation_cpu_ros3 import (
                make_cpu_arrowhead_linear_solver,
                supports_cpu_analytic_arrowhead,
            )

            if supports_cpu_analytic_arrowhead(self._fast_linear_plan):
                linear_solver = make_cpu_arrowhead_linear_solver(self)
        validate_candidate = None
        if getattr(activity, "prepared_provider_version", None) == 1:
            validate_candidate = self._rate
        elif method == "ros3" and forcing is not None:
            # ROS3 has no rate stage at the accepted endpoint.
            validate_candidate = self._validate_forced_pressures
        self.problem = ODEProblem(
            self._rate,
            self._admissible,
            self._jacobian,
            self._partial_time,
            validate_candidate=validate_candidate,
            linear_solver=linear_solver,
        )
        self.solver = AdaptiveSolver(
            self.problem,
            self._initial_scaled,
            time=time,
            method=method,
            atol=tolerance / self._scale,
            rtol=rtol,
            fsal=(self.algorithm_mode == "optimized" and self._forcing is None),
            **controls,
        )
        self._layout_time = self.solver.time
        # Configuration errors surface at construction, not as rejected trials.
        self._rate(time, self.solver.state)

    @staticmethod
    def _tolerances(value, shape, name):
        result = np.asarray(value, dtype=np.float64)
        if (
            result.shape not in ((), shape)
            or not np.all(np.isfinite(result))
            or np.any(result <= 0)
        ):
            raise ValueError(
                f"{name} must be positive finite scalar or full native shape"
            )
        return np.broadcast_to(result, shape)

    def _pack(self, state):
        if self.algorithm_mode == "optimized":
            m_vals = state.particles.masses[
                self._mass_b, self._mass_n, self._mass_t
            ]
            if self._gas_b.size:
                g_vals = state.gas.concentration[self._gas_b, self._gas_s]
                return np.concatenate((m_vals, g_vals))
            return m_vals.copy()
        return np.array(
            [state.particles.masses[index] for index in self._mass_indices]
            + [state.gas.concentration[index] for index in self._gas_indices]
        )

    def _eval_forcing(self, time):
        temperature, pressure = self._forcing(time)
        out = []
        for name, value in (
            ("temperature", temperature),
            ("pressure", pressure),
        ):
            target_shape = getattr(self._base.environment, name).shape
            arr = np.asarray(value, dtype=np.float64)
            if (
                arr.shape not in ((), target_shape)
                or not np.all(np.isfinite(arr))
                or np.any(arr <= 0)
            ):
                raise ValueError(
                    "forcing requires positive finite scalar or box arrays"
                )
            out.append(np.broadcast_to(arr, target_shape))
        return out[0], out[1]

    def _physical_values(self, values):
        physical = values * self._scale
        # An unchanged coordinate must survive a scale/unscale round trip
        # exactly. Changed coordinates retain their ordinary physical value.
        unchanged = values == self._initial_scaled
        physical[unchanged] = self._initial_physical[unchanged]
        return physical

    def _unpack(self, time, values):
        candidate = _cpu_batch.detached(self._base)
        physical = self._physical_values(values)
        if self.algorithm_mode == "optimized":
            candidate.particles.masses[
                self._mass_b, self._mass_n, self._mass_t
            ] = physical[: self._mass_count]
            if self._gas_b.size:
                candidate.gas.concentration[self._gas_b, self._gas_s] = (
                    physical[self._mass_count :]
                )
        else:
            for index, value in zip(
                self._mass_indices, physical[: self._mass_count], strict=True
            ):
                candidate.particles.masses[index] = value
            for gas_index, value in zip(
                self._gas_indices, physical[self._mass_count :], strict=True
            ):
                candidate.gas.concentration[gas_index] = value
        if self._forcing is not None:
            temp, pres = self._eval_forcing(time)
            candidate.environment.temperature[:] = temp
            candidate.environment.pressure[:] = pres
        return candidate

    def _admissible(self, values):
        if np.any(values < 0) or not np.all(np.isfinite(values)):
            return False
        if self.algorithm_mode == "optimized":
            np.copyto(self._work_masses, self._base.particles.masses)
            self._work_masses[self._mass_b, self._mass_n, self._mass_t] = (
                values[: self._mass_count] * self._scale[: self._mass_count]
            )
            return bool(
                np.all(self._work_masses.sum(axis=2)[self._active_mask] > 0)
            )
        masses = self._base.particles.masses.copy()
        for index, value in zip(
            self._mass_indices,
            values[: self._mass_count] * self._scale[: self._mass_count],
            strict=True,
        ):
            masses[index] = value
        active = self._base.particles.population > 0
        return bool(np.all(masses.sum(axis=2)[active] > 0))

    def _load_fast_gas(self, physical, temperatures):
        """Restore all stage concentrations and check ambient pressures (Pa)."""
        gas = self._base.gas
        np.copyto(self._work_gas, gas.concentration)
        if self._gas_b.size:
            self._work_gas[self._gas_b, self._gas_s] = physical[
                self._mass_count :
            ]
        if temperatures is None:
            temperatures = self._base.environment.temperature
        # Fast plans admit only the ideal law. Preserve the operation
        # order of get_partial_pressure for every gas before mapping.
        with np.errstate(over="ignore"):
            partial = (
                self._work_gas
                * GAS_CONSTANT
                * temperatures[:, None]
                / gas.molar_mass
            )
        if not np.isfinite(partial).all():
            raise ValueError("partial gas pressure must be finite")

    def _validate_forced_pressures(self, time, values):
        """Check endpoint pressures on the current forcing segment."""
        vapor = self._strategy.vapor_pressure_strategy
        if self._fast_plan is None:
            state = self._unpack(time, values)
            vapor = _adaptive_vapor(vapor)
            for box, temperature in enumerate(state.environment.temperature):
                gas = _cpu_batch.box_view(state, box).gas
                _native_gas_pressures(vapor, gas, float(temperature))
            return values

        temperatures, _ = self._eval_forcing(time)
        n_gas = len(self._base.gas.name)
        if self._ode_batched_meta is not None:
            from particula.dynamics.condensation._optimized_cpu import (
                _batched_pure_pressures,
            )

            _batched_pure_pressures(vapor, n_gas, temperatures)
        else:
            for temperature in temperatures:
                _native_pure_pressures(vapor, n_gas, temperature)
        self._load_fast_gas(self._physical_values(values), temperatures)
        return values

    def _rate(self, time, values):
        return self._strategy_rate(time, values, self._strategy)

    def _strategy_rate(self, time, values, strategy):  # noqa: C901
        if not self._admissible(values):
            raise TrialDomainError("condensation trial has invalid inventory")
        plan = (
            self._fast_plan
            if strategy is self._strategy
            else self._fast_linear_plan
        )
        if self.algorithm_mode == "optimized" and plan is not None:
            from particula.dynamics.condensation._optimized_cpu import (
                evaluate_fast_box_rates,
            )

            physical = self._physical_values(values)
            np.copyto(self._work_masses, self._base.particles.masses)
            self._work_masses[self._mass_b, self._mass_n, self._mass_t] = (
                physical[: self._mass_count]
            )
            temps = None
            press = None
            if self._forcing is not None:
                temps, press = self._eval_forcing(time)
            self._load_fast_gas(physical, temps)
            self._work_mass_rate.fill(0.0)
            self._work_gas_rate.fill(0.0)
            if (
                self._ode_batched_meta is not None
                and plan is self._fast_plan
                and plan.boxes[0].latent_heat is None
            ):
                from particula.dynamics.condensation._optimized_cpu import (
                    _batched_box_thermo,
                    _evaluate_batched_3d_rates,
                )

                (
                    b_temps_0,
                    b_press_0,
                    b_mfps_0,
                    b_vp_0,
                    b_weights,
                ) = self._ode_batched_meta
                b_temps, b_mfps, b_vp = _batched_box_thermo(
                    plan,
                    temps,
                    press,
                    self._viscosity,
                    b_temps_0,
                    b_press_0,
                    b_mfps_0,
                    b_vp_0,
                )
                bp0 = plan.boxes[0]
                rates_3d = _evaluate_batched_3d_rates(
                    plan,
                    self._work_masses,
                    self._base.particles.population,
                    self._work_gas,
                    b_temps,
                    b_mfps,
                    b_vp,
                    None,
                    None,
                    mixed_precision=False,
                )
                self._work_mass_rate[:, :, bp0.targets] = rates_3d
                if strategy.update_gases and bp0.sources.size:
                    self._work_gas_rate[:, bp0.sources] = -np.einsum(
                        "bn,bnv->bv", b_weights, rates_3d
                    )
            else:
                for box, bp in enumerate(plan.boxes):
                    visc_b = (
                        None
                        if self._viscosity is None
                        else float(self._viscosity[box])
                    )
                    try:
                        rates_vol = evaluate_fast_box_rates(
                            plan,
                            box,
                            self._work_masses[box],
                            self._base.particles.population[box],
                            self._work_gas[box],
                            temperature=None
                            if temps is None
                            else float(temps[box]),
                            pressure=None
                            if press is None
                            else float(press[box]),
                            dynamic_viscosity=visc_b,
                        )
                    except getattr(
                        strategy.activity_strategy, "trial_failure_types", ()
                    ) as error:
                        raise TrialDomainError(
                            f"condensation activity at box {box}, "
                            f"rate at t={time:g}: {error}"
                        ) from error
                    self._work_mass_rate[box, :, bp.targets] = rates_vol.T
                    if strategy.update_gases and bp.sources.size:
                        self._work_gas_rate[box, bp.sources] = -(
                            self._weights[box] @ rates_vol
                        )
            m_rates = self._work_mass_rate[
                self._mass_b, self._mass_n, self._mass_t
            ]
            if self._gas_b.size:
                g_rates = self._work_gas_rate[self._gas_b, self._gas_s]
                return np.concatenate((m_rates, g_rates)) / self._scale
            return m_rates / self._scale

        state = self._unpack(time, values)
        # Keep the original configuration intact for checkpoint identity.
        strategy = copy(strategy)
        retry_types = getattr(
            strategy.activity_strategy, "trial_failure_types", ()
        )
        strategy.vapor_pressure_strategy = _adaptive_vapor(
            strategy.vapor_pressure_strategy, retry_types
        )
        mass_rate = np.zeros_like(state.particles.masses)
        gas_rate = np.zeros_like(state.gas.concentration)
        for box, pairs in enumerate(self._maps):
            view = _cpu_batch.box_view(state, box)
            try:
                rate = strategy.mass_transfer_rate(
                    view.particles,
                    view.gas,
                    float(view.environment.temperature[0]),
                    float(view.environment.pressure[0]),
                    None
                    if self._viscosity is None
                    else float(self._viscosity[box]),
                )
            except _PartialPressureError as failure:
                # Raising here temporarily makes the guard the context.
                # Restore the interpreter's exception chain directly, even
                # if the provider makes exception attributes read-only.
                original = failure.__cause__
                context = BaseException.__context__.__get__(original)
                try:
                    raise original  # noqa: B904
                finally:
                    BaseException.__context__.__set__(original, context)
            except retry_types as error:
                raise TrialDomainError(
                    f"condensation activity at box {box}, "
                    f"rate at t={time:g}: {error}"
                ) from error
            mass_rate[box] = rate
            if strategy.update_gases:
                for source, target in pairs:
                    gas_rate[box, source] = -np.dot(
                        self._weights[box], rate[:, target]
                    )
        if self.algorithm_mode == "optimized":
            m_rates = mass_rate[self._mass_b, self._mass_n, self._mass_t]
            if self._gas_b.size:
                g_rates = gas_rate[self._gas_b, self._gas_s]
                return np.concatenate((m_rates, g_rates)) / self._scale
            return m_rates / self._scale
        return (
            np.array(
                [mass_rate[index] for index in self._mass_indices]
                + [gas_rate[index] for index in self._gas_indices]
            )
            / self._scale
        )

    def _jacobian(self, time, values):
        from particula.execution._condensation_jacobian import (
            coordinate_steps,
            sparse_jacobian,
            supports_local_rates,
        )

        if values.size > 64 and supports_local_rates(self._strategy):
            return sparse_jacobian(self, time, values)

        # Keep physical perturbations local after large wet-to-dry changes.
        differences = coordinate_steps(self, values)

        def rate(state):
            return self._strategy_rate(time, state, self._linear_strategy)

        # Central differences do not use the unperturbed rate.
        base = None
        jacobian = np.empty((values.size, values.size))
        for index in range(values.size):
            delta = differences[index]
            plus, minus = values.copy(), values.copy()
            plus[index] += delta
            minus[index] -= delta
            if self._admissible(minus):
                jacobian[:, index] = (rate(plus) - rate(minus)) / (2 * delta)
            else:
                if base is None:
                    base = rate(values)
                jacobian[:, index] = (rate(plus) - base) / delta
        return jacobian

    def _partial_time(self, time, values):
        if self._forcing is None:
            return np.zeros_like(values)
        delta = np.sqrt(np.finfo(float).eps) * max(abs(time), 1.0)
        if type(self._forcing) is _EnvironmentSegment:
            delta = min(delta, self._forcing.end - time)
        if delta <= 0:
            return np.zeros_like(values)
        return (
            self._strategy_rate(time + delta, values, self._linear_strategy)
            - self._strategy_rate(time, values, self._linear_strategy)
        ) / delta

    @property
    def time(self):
        """Return accepted absolute time [s]."""
        return self.solver.time

    def step(self, bound):
        """Accept one physical step no later than bound [s]."""
        bound = AdaptiveSolver._scalar(bound, "bound", positive=False)
        before = self.solver.time
        with forcing_interval(self, bound) as endpoint:
            after = self.solver.step(endpoint)
        if seen_marks() is not None and after > before:
            note_gap(
                "CondensationODE omits adaptive growth physics from this "
                "report. Check the condensation models separately from "
                "the integrator."
            )
        return after

    @unqualified
    def snapshot(self):
        """Return detached accepted native state, including forcing."""
        state = self._unpack(self.time, self.solver.state)
        if self._statistical_layout is not None:
            state.particles = self._statistical_layout.restore(
                state.particles,
                self.time - self._layout_time,
                allow_retirement=False,
            )
        return state
