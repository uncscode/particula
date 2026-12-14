"""ROS3 stages with coupled material blocks and conservative reservoirs."""

import numpy as np
import warp as wp

from particula.execution import _condensation_block_kernels as block
from particula.execution import _condensation_reservoirs as reservoirs
from particula.execution import _condensation_ros3_kernels as algebra
from particula.execution._gpu_condensation_ros3 import ROS3Stages
from particula.execution.forcing import _EnvironmentSegment


class BlockROS3Stages(ROS3Stages):
    """Store O(particles * exchanging_materials**2) device scratch."""

    def __init__(self, owner, pairs):
        self.pairs = pairs
        self.width = len(pairs)
        self.plus, self.minus, self.span, self.rhs, self.partial = (
            owner._array(np.zeros(owner._size)) for _ in range(5)
        )
        self.increments = tuple(
            owner._array(np.zeros(owner._size)) for _ in range(3)
        )
        particles = owner._shape[0] * owner._shape[1]
        shape = (particles, self.width, self.width)
        self.local, self.gas_column, self.inverse, self.response = (
            owner._array(np.zeros(shape)) for _ in range(4)
        )
        self.augmented = owner._array(
            np.zeros((particles, self.width, 2 * self.width))
        )
        self.particular = owner._array(np.zeros((particles, self.width)))
        self.schur = owner._array(
            np.zeros((owner._shape[0], self.width, self.width + 1))
        )
        self.schur_saved = owner._array(
            np.zeros((owner._shape[0], self.width, self.width))
        )
        self.parts = owner._array(
            np.zeros(
                (
                    owner._shape[0] * self.width,
                    self.width + 1,
                    max(1, min(64, owner._shape[1])),
                )
            )
        )
        self.sources = owner._array([s for s, _ in pairs], wp.int32)
        self.targets = owner._array([t for _, t in pairs], wp.int32)
        reverse_target = np.full(owner._shape[2], -1, dtype=np.int32)
        reverse_source = np.full(owner._gas_shape[1], -1, dtype=np.int32)
        for i, (s, t) in enumerate(pairs):
            reverse_target[t] = reverse_source[s] = i
        self.reverse_target = owner._array(reverse_target, wp.int32)
        self.reverse_source = owner._array(reverse_source, wp.int32)
        self.h = owner._array(np.ones(1))
        self._factorized = False
        self._schur_h: float | None = None

    def linearize(self, owner):  # noqa: C901
        """Color independent particles, retaining every cross-material row."""
        self._factorized = False
        if (
            getattr(owner, "algorithm_mode", "reference") == "optimized"
            and owner._provider is None
            and owner._plan.values["activity_mode"] != 2
        ):
            if not getattr(owner, "_device_control", False):
                owner._invalid.zero_()
            if owner._forcing is not None:
                temperature, pressure = owner._environment(owner.time)
                owner._temperature.assign(np.array(temperature, copy=True))
                owner._pressure.assign(np.array(pressure, copy=True))
                owner._refresh_environment_cache()
            self.linearize_fused_device(owner, invert_1d=False)
            owner._status()
        elif (
            getattr(owner, "algorithm_mode", "reference") == "optimized"
            and owner._provider is None
        ):
            owner.statistics.jacobian_calls += 1
            owner._rate(owner.time, owner._state, owner._rates[0])
            from particula.execution import _condensation_ode_opt as ode_opt

            owner._launch(
                ode_opt.fused_block_jacobian,
                owner._shape[:2],
                [
                    owner._state,
                    owner._scale,
                    owner._initial_scaled,
                    owner._initial_physical,
                    owner._masses,
                    owner._counts,
                    owner._inv_density,
                    owner._gas,
                    owner._vapor,
                    owner._molar,
                    owner._sqrt_air_molar,
                    owner._tension,
                    owner._inv_surface_density,
                    owner._inv_surface_reference,
                    owner._opt_phases,
                    owner._inv_references,
                    owner._inv_activity_density,
                    owner._kappas,
                    owner._bat_table,
                    wp.int32(owner._plan.values["activity_mode"]),
                    wp.int32(owner._plan.values["water"]),
                    owner._accommodation,
                    owner._diffusion,
                    owner._mean_free_path,
                    owner._temperature,
                    owner._forward,
                    self.targets,
                    self.sources,
                    self.local,
                    self.gas_column,
                    owner._invalid,
                ],
            )
            owner._status()
        else:
            owner.statistics.jacobian_calls += 1
            owner._rate(owner.time, owner._state, owner._rates[0])
            for column, (source, target) in enumerate(self.pairs):
                for gas_column, derivative in enumerate(
                    (self.local, self.gas_column)
                ):
                    owner._launch(
                        algebra.perturb,
                        owner._size,
                        [
                            owner._state,
                            owner._scale,
                            owner._counts,
                            owner._shape[2],
                            owner._gas_shape[1],
                            target,
                            source,
                            gas_column,
                            self.plus,
                            self.minus,
                            self.span,
                        ],
                    )
                    owner._rate(
                        owner.time, self.plus, owner._rates[2], linearize=True
                    )
                    owner._rate(
                        owner.time, self.minus, owner._rates[3], linearize=True
                    )
                    owner._launch(
                        block.extract,
                        self.particular.shape,
                        [
                            owner._rates[2],
                            owner._rates[3],
                            self.span,
                            owner._counts,
                            self.targets,
                            self.sources,
                            owner._shape[2],
                            owner._gas_shape[1],
                            column,
                            gas_column,
                            derivative,
                            owner._invalid,
                        ],
                    )
                    owner._status()
        self.partial.zero_()
        if owner._forcing is not None:
            delta = np.sqrt(np.finfo(float).eps) * max(abs(owner.time), 1.0)
            if type(owner._forcing) is _EnvironmentSegment:
                delta = min(delta, owner._forcing.end - owner.time)
            if delta > 0:
                owner.statistics.time_derivative_calls += 1
                base = owner._rates[0]
                if owner._flux_guard is not None:
                    base = owner._rates[2]
                    owner._rate(owner.time, owner._state, base, linearize=True)
                owner._rate(
                    owner.time + delta,
                    owner._state,
                    owner._rates[3],
                    linearize=True,
                )
                owner._launch(
                    algebra.partial_time,
                    owner._size,
                    [
                        base,
                        owner._rates[3],
                        wp.float64(delta),
                        self.partial,
                    ],
                )

    def linearize_fused_device(self, owner, *, invert_1d: bool = False):
        """Fused unpack, rates, analytic Jacobian, and optional 1D elim."""
        from particula.execution import _condensation_ode_opt as ode_opt

        self._factorized = invert_1d
        owner.statistics.jacobian_calls += 1
        owner.statistics.rate_calls += 1
        if invert_1d:
            owner.statistics.factorizations += 1
        resolved = wp.int32(
            owner._base.particles.distribution_type == "particle_resolved"
        )
        slot_dim = (
            owner._shape[0],
            max(owner._shape[1], owner._gas_shape[1]),
        )
        owner._launch(
            ode_opt.unpack_rates_and_analytic_jacobian,
            slot_dim,
            [
                owner._state,
                owner._scale,
                owner._initial_scaled,
                owner._initial_physical,
                owner._masses,
                owner._counts,
                owner._inv_density,
                owner._gas,
                owner._vapor,
                owner._molar,
                owner._inv_molar,
                owner._sqrt_air_molar,
                owner._tension,
                owner._inv_surface_density,
                owner._inv_surface_reference,
                owner._opt_phases,
                owner._inv_references,
                owner._inv_activity_density,
                owner._kappas,
                owner._bat_table,
                wp.int32(owner._plan.values["activity_mode"]),
                wp.int32(owner._plan.values["water"]),
                owner._fs_a_num,
                owner._fs_a_lin,
                owner._diffusion,
                owner._mean_free_path,
                owner._temperature,
                owner._forward,
                self.targets,
                self.reverse_target,
                resolved,
                wp.int32(1 if invert_1d else 0),
                self.h,
                owner._mass_rate,
                owner._rates[0],
                self.local,
                self.gas_column,
                self.inverse,
                self.response,
                self.particular,
                owner._invalid,
            ],
        )
        owner._launch_pack_gas_rate(owner._rates[0])

    def factorize_only(self, owner):
        """Factorize particle blocks once per trial using device step h."""
        owner.statistics.factorizations += 1
        owner._launch(
            block.invert_local,
            self.local.shape[0],
            [
                self.local,
                self.h,
                self.augmented,
                self.inverse,
                owner._invalid,
            ],
        )
        owner._status()
        self._factorized = True

    def solve_from_eliminated(self, owner, result, *, stage=1, rhs=None):
        """Assemble Schur complement and back-substitute after elimination."""
        from particula.execution import _condensation_ode_opt as ode_opt

        rhs_vec = self.rhs if rhs is None else rhs
        use_mb = (
            owner.device.is_cuda
            and owner._shape[0] * self.width < 16
            and owner._shape[1] >= 32768
            and self.parts.shape[2] >= 4
        )
        if self.width == 1:
            source_gas, target_mat = self.pairs[0]
            if use_mb:
                owner._launch_tiled(
                    ode_opt.assemble_schur_1d_multiblock,
                    [owner._shape[0], self.parts.shape[2]],
                    [
                        self.local,
                        self.response,
                        self.particular,
                        owner._counts,
                        owner._volume,
                        owner._scale,
                        target_mat,
                        source_gas,
                        owner._shape[2],
                        owner._gas_shape[1],
                        stage,
                        self.parts,
                    ],
                    ode_opt.BLOCK_DIM,
                )
                owner._launch_tiled(
                    ode_opt.finish_schur_1d_multiblock,
                    [owner._shape[0]],
                    [
                        self.parts,
                        rhs_vec,
                        source_gas,
                        owner._mass_size,
                        owner._gas_shape[1],
                        self.h,
                        stage,
                        self.schur,
                        result,
                        owner._invalid,
                    ],
                    64,
                )
            else:
                owner._launch_tiled(
                    ode_opt.assemble_and_solve_schur_1d_tiled,
                    [owner._shape[0]],
                    [
                        self.local,
                        self.response,
                        self.particular,
                        owner._counts,
                        owner._volume,
                        owner._scale,
                        rhs_vec,
                        target_mat,
                        source_gas,
                        owner._shape[2],
                        owner._gas_shape[1],
                        self.h,
                        stage,
                        self.schur,
                        result,
                        owner._invalid,
                    ],
                    ode_opt.BLOCK_DIM,
                )
        else:
            if use_mb:
                # Warp supports up to 4 launch dims; fold (box, row) into dim0.
                owner._launch_tiled(
                    ode_opt.assemble_schur_multiblock,
                    [
                        owner._shape[0] * self.width,
                        self.width + 1,
                        self.parts.shape[2],
                    ],
                    [
                        self.local,
                        self.response,
                        self.particular,
                        owner._counts,
                        owner._volume,
                        owner._scale,
                        self.targets,
                        self.sources,
                        owner._shape[2],
                        owner._gas_shape[1],
                        stage,
                        self.parts,
                    ],
                    ode_opt.BLOCK_DIM,
                )
                owner._launch_tiled(
                    ode_opt.finish_schur_multiblock,
                    [owner._shape[0], self.width, self.width + 1],
                    [
                        self.parts,
                        rhs_vec,
                        self.sources,
                        owner._mass_size,
                        owner._gas_shape[1],
                        self.h,
                        stage,
                        self.schur_saved,
                        self.schur,
                    ],
                    64,
                )
            else:
                owner._launch_tiled(
                    ode_opt.assemble_schur_stage_tiled,
                    [owner._shape[0], self.width, self.width + 1],
                    [
                        self.local,
                        self.response,
                        self.particular,
                        owner._counts,
                        owner._volume,
                        owner._scale,
                        rhs_vec,
                        self.targets,
                        self.sources,
                        owner._shape[2],
                        owner._gas_shape[1],
                        self.h,
                        stage,
                        self.schur_saved,
                        self.schur,
                    ],
                    ode_opt.BLOCK_DIM,
                )
            owner._launch(
                block.solve_reservoirs,
                owner._shape[0],
                [
                    self.schur,
                    self.sources,
                    owner._mass_size,
                    owner._gas_shape[1],
                    result,
                    owner._invalid,
                ],
            )
        owner._launch(
            block.back_substitute,
            owner._size,
            [
                self.response,
                self.particular,
                rhs_vec,
                self.targets,
                self.sources,
                self.reverse_target,
                self.reverse_source,
                owner._shape[1],
                owner._shape[2],
                owner._gas_shape[1],
                self.h,
                result,
                owner._invalid,
            ],
        )
        owner.statistics.linear_solves += 1
        owner._status()

    def solve(self, owner, h, result):
        """Factor once per trial and solve each stage on device."""
        fresh_factor = not self._factorized or (
            h is not None and self._schur_h != h
        )
        if not self._factorized:
            if h is not None:
                self.h.assign(np.array([h]))
            owner._launch(
                block.invert_local,
                self.local.shape[0],
                [
                    self.local,
                    self.h,
                    self.augmented,
                    self.inverse,
                    owner._invalid,
                ],
            )
            self._factorized = True
        stage = 1 if fresh_factor else 2
        if h is not None:
            self._schur_h = h
        if (
            getattr(owner, "algorithm_mode", "optimized") == "optimized"
            and not fresh_factor
        ):
            from particula.execution import _condensation_ode_opt as ode_opt

            owner._launch(
                ode_opt.eliminate_particular_only,
                self.particular.shape,
                [
                    self.inverse,
                    self.rhs,
                    self.targets,
                    owner._shape[2],
                    self.particular,
                ],
            )
        else:
            owner._launch(
                block.eliminate_local,
                self.particular.shape,
                [
                    self.inverse,
                    self.gas_column,
                    self.rhs,
                    self.targets,
                    owner._shape[2],
                    self.response,
                    self.particular,
                ],
            )
        if getattr(owner, "algorithm_mode", "optimized") == "optimized":
            from particula.execution import _condensation_ode_opt as ode_opt

            use_mb = (
                owner.device.is_cuda
                and owner._shape[0] * self.width < 16
                and owner._shape[1] >= 32768
                and self.parts.shape[2] >= 4
            )
            if use_mb:
                owner._launch_tiled(
                    ode_opt.assemble_schur_multiblock,
                    [
                        owner._shape[0] * self.width,
                        self.width + 1,
                        self.parts.shape[2],
                    ],
                    [
                        self.local,
                        self.response,
                        self.particular,
                        owner._counts,
                        owner._volume,
                        owner._scale,
                        self.targets,
                        self.sources,
                        owner._shape[2],
                        owner._gas_shape[1],
                        stage,
                        self.parts,
                    ],
                    ode_opt.BLOCK_DIM,
                )
                owner._launch_tiled(
                    ode_opt.finish_schur_multiblock,
                    [owner._shape[0], self.width, self.width + 1],
                    [
                        self.parts,
                        self.rhs,
                        self.sources,
                        owner._mass_size,
                        owner._gas_shape[1],
                        self.h,
                        stage,
                        self.schur_saved,
                        self.schur,
                    ],
                    64,
                )
            else:
                owner._launch_tiled(
                    ode_opt.assemble_schur_stage_tiled,
                    [owner._shape[0], self.width, self.width + 1],
                    [
                        self.local,
                        self.response,
                        self.particular,
                        owner._counts,
                        owner._volume,
                        owner._scale,
                        self.rhs,
                        self.targets,
                        self.sources,
                        owner._shape[2],
                        owner._gas_shape[1],
                        self.h,
                        stage,
                        self.schur_saved,
                        self.schur,
                    ],
                    ode_opt.BLOCK_DIM,
                )
        else:
            owner._launch(
                reservoirs.assemble_parts,
                (
                    owner._shape[0],
                    self.width,
                    (self.width + 1) * self.parts.shape[2],
                ),
                [
                    self.local,
                    self.response,
                    self.particular,
                    owner._counts,
                    owner._volume,
                    owner._scale,
                    self.rhs,
                    self.targets,
                    self.sources,
                    owner._shape[2],
                    owner._gas_shape[1],
                    int(
                        owner._base.particles.distribution_type
                        == "particle_resolved"
                    ),
                    self.h,
                    self.parts,
                ],
            )
            owner._launch(
                reservoirs.finish_schur,
                self.schur.shape,
                [
                    self.parts,
                    self.rhs,
                    self.sources,
                    owner._mass_size,
                    owner._gas_shape[1],
                    self.h,
                    self.schur,
                ],
            )
        owner._launch(
            block.solve_reservoirs,
            owner._shape[0],
            [
                self.schur,
                self.sources,
                owner._mass_size,
                owner._gas_shape[1],
                result,
                owner._invalid,
            ],
        )
        owner._launch(
            block.back_substitute,
            owner._size,
            [
                self.response,
                self.particular,
                self.rhs,
                self.targets,
                self.sources,
                self.reverse_target,
                self.reverse_source,
                owner._shape[1],
                owner._shape[2],
                owner._gas_shape[1],
                self.h,
                result,
                owner._invalid,
            ],
        )
        owner.statistics.linear_solves += 1
        owner._status()
