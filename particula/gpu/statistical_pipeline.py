"""Bind fixed-capacity statistical event operations on the prepared stream."""

import numpy as np
import warp as wp

from particula.dynamics import Coagulation, Dilution, Nucleation, WallLoss
from particula.dynamics.statistical_loss import validate_process
from particula.execution.extension_registry import (
    PreparedOperation,
    ProcessCapabilities,
)
from particula.gpu.kernels import _statistical_coagulation as collision
from particula.gpu.kernels import _statistical_loss as loss
from particula.gpu.kernels import _statistical_pipeline as kernels
from particula.gpu.warp_types import WarpParticleData


def _scratch(live):
    """Allocate separate buffers for compaction and exchange."""
    trial = kernels.Edges()
    trial.particles = WarpParticleData()
    for name in ("masses", "population", "charge"):
        setattr(
            trial.particles, name, wp.empty_like(getattr(live.particles, name))
        )
    trial.particles.volume = live.particles.volume
    trial.particles.density = live.particles.density
    trial.labels = wp.empty_like(live.labels)
    trial.pools = wp.empty_like(live.pools)
    trial.counters = wp.empty_like(live.counters)
    trial.next_origin = wp.empty_like(live.next_origin)
    return trial


def _fields(edges):
    """Return writable endpoint arrays in a stable copy order."""
    return (
        edges.particles.masses,
        edges.particles.population,
        edges.particles.charge,
        edges.labels,
    )


class StatisticalWorkspace:
    """Fixed event scratch shared by one owner’s split operators."""

    def __init__(self, owner, side):
        """Bind endpoints and counters on the owner stream."""
        session = owner._session
        self.device = owner.device.native
        self.failure = owner._device_failure
        self.duration = owner.time_step
        self.environment = session.environment
        self.gas = session.gas
        self.live = kernels.Edges()
        self.live.particles = session.particles
        (
            self.live.labels,
            self.live.pools,
            self.keys,
            self.live.counters,
            self.live.next_origin,
        ) = side
        self.trial = _scratch(self.live)
        self.counters = self.trial.counters
        self.shape = self.live.labels.shape[:2]
        self.boxes, self.slots = self.shape
        self.status = self.zeros(self.boxes, wp.int32)
        self.state = collision.Cohorts()
        self.state.mass = self.zeros(
            (*self.shape, session.particles.masses.shape[2])
        )
        self.state.count = self.zeros(self.shape)
        self.state.charge = self.zeros(self.shape, wp.int64)
        self.state.origin = self.zeros(self.shape, wp.int32)
        self.state.subgroup = self.zeros(self.shape, wp.int32)
        self.point = self.zeros(self.shape, wp.bool)
        self.radius = self.zeros(self.shape)
        self.effective = self.zeros(self.shape)

    def zeros(self, shape, dtype=wp.float64):
        """Reserve physical or integer work arrays at bind time."""
        return wp.zeros(shape, dtype=dtype, device=self.device)

    def upload(self, values):
        """Copy immutable operator constants on the owning device."""
        return wp.array(values, device=self.device, copy=True)

    def operation(
        self, name, launches, *, reset=(), transport=False, role=1, commit=()
    ):
        """Freeze array references for uncaptured and graph execution."""
        trial = _fields(self.trial)
        if transport:
            trial += (self.trial.pools,)
        else:
            launches.insert(
                0,
                (
                    kernels.gather,
                    self.shape,
                    [
                        self.live,
                        self.trial,
                        self.state,
                        self.point,
                        self.radius,
                        self.effective,
                        self.status,
                        name == "collision",
                        self.failure,
                    ],
                ),
            )
            launches.append(
                (
                    kernels.scatter,
                    self.shape,
                    [
                        self.live,
                        self.trial,
                        self.state,
                        role,
                        self.status,
                        self.failure,
                    ],
                )
            )
        # Birth can increase a matching point in an existing subgroup.
        # All trial flanks must be ready before checking the subgroup sum.
        if name == "birth":
            launches.append(
                (
                    kernels.validate_birth_counts,
                    self.shape,
                    [self.trial, self.failure],
                )
            )
        # Publish and any gas debit must honor a latched failure.
        launches.append(
            (
                kernels.publish,
                self.shape,
                [self.live, self.trial, transport, self.failure],
            )
        )
        launches.extend(commit)
        clear = (*trial, self.status, *reset)

        def enqueue():
            """Launch the complete stage without allocations or host reads."""
            for array in clear:
                array.zero_()
            for launch in launches:
                if len(launch) == 4:
                    kernel, shape, inputs, block_dim = launch
                    wp.launch_tiled(
                        kernel,
                        dim=shape,
                        inputs=inputs,
                        block_dim=block_dim,
                        device=self.device,
                    )
                else:
                    kernel, shape, inputs = launch
                    wp.launch(kernel, shape, inputs=inputs, device=self.device)

        return PreparedOperation(
            "statistical." + name,
            enqueue,
            (clear, launches),
            ProcessCapabilities(resident=True, capture=True, checkpoint=True),
        )

    def source(self, process, gas, particles):
        """Plan gas-limited production and activate matching or idle points."""
        from particula.dynamics.nucleation.nucleation_strategies import (
            KineticNucleationStrategy,
        )
        from particula.dynamics.nucleation.particle_source import (
            get_nucleation_event_mass,
        )
        from particula.dynamics.nucleation.species_mapping import (
            get_nucleation_source_mass,
        )
        from particula.dynamics.nucleation.statistical_source import (
            get_source_inputs,
        )
        from particula.gpu.kernels.nucleation import _plan_demand_work
        from particula.gpu.statistical_source import _admit_source

        source = process.source_config
        strategy = source.strategy
        molecules = np.asarray(strategy.injection_composition.molecule_counts)
        if np.any(molecules > np.iinfo(np.int32).max):
            raise ValueError("device nucleation molecule count exceeds int32")
        event = get_nucleation_event_mass(molecules, gas.molar_mass)
        dry = get_nucleation_source_mass(
            particles.n_species, gas, source.species_map, event
        )
        limit = process.commit_config.maximum_slot_weight
        _, mass, charge = get_source_inputs(
            particles,
            np.zeros(self.boxes),
            np.r_[dry, 0.0],
            process.commit_config.source_charge,
            limit,
        )
        saturation = strategy.validity_domain.saturation
        admitted = self.zeros(self.boxes)
        removal = self.zeros(self.gas.concentration.shape)
        invalid = self.zeros(2, wp.int32)
        number = self.zeros(self.boxes)
        event_mass = self.upload(event)
        demand = [
            self.gas.concentration,
            self.gas.molar_mass,
            self.environment.saturation_ratio,
            self.upload(molecules.astype(np.int32)),
            event_mass,
            gas.n_species,
            source.precursor_index,
            int(saturation is not None),
            0.0 if saturation is None else saturation.lower,
            strategy.coefficient,
            strategy.survival_factor,
            self.duration,
            int(type(strategy) is KineticNucleationStrategy),
            number,
            self.zeros(self.boxes),
            self.zeros(self.boxes),
            admitted,
            removal,
            self.zeros(self.boxes, wp.int32),
            invalid,
            self.failure,
        ]
        state = self.state
        launches = [(_plan_demand_work, self.boxes, demand)]
        if strategy.coefficient and strategy.survival_factor:
            domain = strategy.validity_domain
            bounds = domain.precursor_number_concentration
            launches.append(
                (
                    kernels.check_domain,
                    self.boxes,
                    [
                        number,
                        self.environment.temperature,
                        self.environment.saturation_ratio,
                        source.precursor_index,
                        bounds.lower,
                        bounds.upper,
                        domain.temperature.lower,
                        domain.temperature.upper,
                        -1.0 if saturation is None else saturation.upper,
                        invalid,
                        self.failure,
                    ],
                )
            )
        return self.operation(
            "birth",
            launches
            + [
                (
                    kernels.validate_source_debit,
                    self.boxes,
                    [
                        self.gas.concentration,
                        removal,
                        event_mass,
                        admitted,
                        invalid,
                        self.failure,
                    ],
                ),
                (
                    _admit_source,
                    self.boxes,
                    [
                        state.count,
                        state.mass,
                        state.charge,
                        self.point,
                        admitted,
                        self.live.particles.volume,
                        self.upload(mass),
                        self.upload(charge),
                        limit,
                        self.status,
                    ],
                ),
            ],
            commit=[
                (
                    kernels.debit_source,
                    removal.shape,
                    [
                        self.gas.concentration,
                        removal,
                        self.status,
                        self.failure,
                    ],
                ),
            ],
            reset=(invalid, admitted),
            role=2,
        )

    def sink(self, process):
        """Apply member survival and co-dilute gas and free ion inventories."""
        from particula.gpu.kernels import _statistical_loss_opt as loss_opt
        from particula.gpu.statistical_loss import _chamber

        dilution = validate_process(process)
        chamber = _chamber(process, dilution)
        mode = getattr(process, "algorithm_mode", "optimized")
        depth = self.zeros(self.shape)
        starts = self.zeros(self.shape, wp.uint64)
        stochastic = int(process.statistical_survival == "binomial")
        state = self.state
        if mode == "optimized":
            gas_transport = self.zeros((self.boxes, 2))
            c_kind = int(chamber.kind)
            c_charged = int(chamber.charged)
            c_field = float(chamber.field)
            if c_kind == 0:
                launches = [
                    (
                        loss_opt.validate_tp_only,
                        self.boxes,
                        [
                            self.environment.temperature,
                            self.environment.pressure,
                            self.status,
                        ],
                    )
                ]
            else:
                launches = [
                    (
                        loss_opt.loss_gas_transport,
                        self.boxes,
                        [
                            self.environment.temperature,
                            self.environment.pressure,
                            gas_transport,
                            self.status,
                        ],
                    )
                ]
            if stochastic:
                launches.extend(
                    [
                        (
                            loss_opt.integrated_loss_from_gas,
                            self.shape,
                            [
                                chamber,
                                self.environment.temperature,
                                gas_transport,
                                self.radius,
                                self.effective,
                                state.charge,
                                state.count,
                                self.duration,
                                depth,
                                self.status,
                            ],
                        ),
                        (
                            loss.reserve_tickets,
                            self.boxes,
                            [
                                state.count,
                                depth,
                                self.counters,
                                starts,
                                self.status,
                            ],
                        ),
                        (
                            loss.apply_survival,
                            self.shape,
                            [
                                state.count,
                                depth,
                                self.keys,
                                starts,
                                stochastic,
                                self.status,
                                state.count,
                            ],
                        ),
                    ]
                )
            elif c_kind == 0:
                depth_val = float(chamber.coefficient) * float(self.duration)
                surv_factor = (
                    float(np.exp(-depth_val))
                    if np.isfinite(depth_val) and 0.0 <= depth_val <= 700.0
                    else 0.0
                )
                launches.append(
                    (
                        loss_opt.fused_dilution_expected_loss,
                        self.shape,
                        [
                            state.count,
                            depth_val,
                            surv_factor,
                            state.count,
                            self.status,
                        ],
                    )
                )
            elif c_kind == 1 and c_charged == 0 and c_field == 0.0:
                launches.append(
                    (
                        loss_opt.fused_spherical_neutral_expected_loss,
                        self.shape,
                        [
                            float(chamber.eddy),
                            float(chamber.radius),
                            self.environment.temperature,
                            gas_transport,
                            self.radius,
                            self.effective,
                            state.count,
                            self.duration,
                            state.count,
                            self.status,
                        ],
                    )
                )
            else:
                launches.append(
                    (
                        loss_opt.fused_expected_loss,
                        self.shape,
                        [
                            chamber,
                            self.environment.temperature,
                            gas_transport,
                            self.radius,
                            self.effective,
                            state.charge,
                            state.count,
                            self.duration,
                            state.count,
                            self.status,
                        ],
                    )
                )
        else:
            launches = [
                (
                    loss.integrated_loss,
                    self.shape,
                    [
                        chamber,
                        self.environment.temperature,
                        self.environment.pressure,
                        self.radius,
                        self.effective,
                        state.charge,
                        state.count,
                        self.duration,
                        depth,
                        self.status,
                    ],
                )
            ]
            if stochastic:
                launches.append(
                    (
                        loss.reserve_tickets,
                        self.boxes,
                        [
                            state.count,
                            depth,
                            self.counters,
                            starts,
                            self.status,
                        ],
                    )
                )
            launches.append(
                (
                    loss.apply_survival,
                    self.shape,
                    [
                        state.count,
                        depth,
                        self.keys,
                        starts,
                        stochastic,
                        self.status,
                        state.count,
                    ],
                )
            )
        commit = []
        if dilution is not None:
            for amount in (self.gas.concentration, self.live.pools):
                if amount.size:
                    commit.append(
                        (
                            kernels.attenuate,
                            amount.shape,
                            [amount, dilution * self.duration, self.failure],
                        )
                    )
        return self.operation("loss", launches, commit=commit)

    def collide(self, process):  # noqa: C901
        """Bind the weighted full-pair law and per-parcel work bounds."""
        from particula.execution.prepared_processes import (
            _get_coagulation_mechanism,
        )
        from particula.execution.prepared_statistical_coagulation import (
            _get_plan,
        )
        from particula.gpu.dynamics.van_der_waals import (
            CaptureData,
            prepare_capture,
        )
        from particula.gpu.kernels import (
            _statistical_coagulation_opt as opt_col,
        )
        from particula.gpu.kernels._coagulation_config import (
            BROWNIAN_MECHANISM_FLAG,
            CHARGED_HARD_SPHERE_MECHANISM_FLAG,
            SEDIMENTATION_SP2016_MECHANISM_FLAG,
            VAN_DER_WAALS_MECHANISM_FLAG,
            resolve_coagulation_mechanism_config,
            validate_coagulation_mechanism_capabilities,
        )

        plan = _get_plan(process)
        config = _get_coagulation_mechanism(plan)
        resolved = resolve_coagulation_mechanism_config(config)
        validate_coagulation_mechanism_capabilities(resolved)
        capture = CaptureData()
        if resolved.mask & VAN_DER_WAALS_MECHANISM_FLAG:
            capture = prepare_capture(
                config.hamaker_constant,
                config.relative_permittivity,
                self.device,
            )
        forcing = collision.Forcing()
        forcing.max_batch_size = float(process.statistical_max_batch_size)
        forcing.temperature = self.environment.temperature
        forcing.pressure = self.environment.pressure
        forcing.volume = self.live.particles.volume
        forcing.dissipation = self.upload(
            np.full(
                self.boxes,
                plan.values.get("turbulent_dissipation", 0.0),
                dtype=float,
            )
        )
        forcing.fluid_density = self.upload(
            np.full(
                self.boxes, plan.values.get("fluid_density", 1.2), dtype=float
            )
        )
        race = collision.Race()
        race.status = self.status
        race.events = self.zeros(self.boxes, wp.int32)
        race.extent = self.zeros(self.boxes, wp.int32)
        race.elapsed = self.zeros(self.boxes)
        race.radius = self.radius
        race.wet_mass = self.zeros(self.shape)
        race.row_rate = self.zeros(self.shape)
        race.rate = self.zeros(self.boxes)
        race.settling_density = self.zeros(self.boxes)
        race.subgroup_count = self.zeros((self.boxes, 2 * self.slots))
        mask = resolved.mask | (resolved.charged_model << 8)
        override = (
            -1.0 if plan.values.get("mean_sedimentation_density") else 0.0
        )
        if resolved.algorithm_mode == "optimized":
            # Grouped jumps need the general tiled full-pair rebuild.
            unit = process.statistical_max_batch_size == 1
            from particula.gpu.kernels import _statistical_coagulation_v3 as v3

            transport = opt_col.Transport()
            transport.gas = self.zeros((self.boxes, 6))
            transport.diffusivity = self.zeros(self.shape)
            transport.collection_length = self.zeros(self.shape)
            transport.thermal_speed = self.zeros(self.shape)
            transport.settling_speed = self.zeros(self.shape)
            transport.collection_length_sq = self.zeros(self.shape)
            transport.thermal_speed_sq = self.zeros(self.shape)
            transport.row_sed_rate = self.zeros(self.shape)
            col_scratch = self.zeros(self.shape)
            row_recompute = self.zeros(self.shape, wp.int32)
            sg_last = self.zeros((self.boxes, 2 * self.slots), wp.int32)
            slice_sums = self.zeros((self.boxes, opt_col.BOX_BLOCK_DIM))
            if unit and mask == BROWNIAN_MECHANISM_FLAG:
                n_rblk = (self.slots + 3) // 4
                row_launches = [
                    (
                        v3.row_hazards_brownian_prefix,
                        self.shape,
                        [self.state, race, forcing, transport, sg_last],
                    ),
                    (
                        v3.row_hazards_brownian_4rows_tiled,
                        [self.boxes, n_rblk],
                        [self.state, race, forcing, transport, sg_last],
                        v3.ROW_BLOCK_DIM,
                    ),
                    (
                        v3.row_hazards_brownian_fallback_tiled,
                        [self.boxes, (self.slots + 15) // 16],
                        [self.state, race, forcing, transport],
                        v3.ROW_BLOCK_DIM,
                    ),
                ]
            elif unit and (mask & 0xFF) == CHARGED_HARD_SPHERE_MECHANISM_FLAG:
                buckets = v3.ChargeBuckets()
                buckets.slot = self.zeros(self.shape, wp.int32)
                buckets.radius = self.zeros(self.shape)
                buckets.diffusivity = self.zeros(self.shape)
                buckets.thermal_speed_sq = self.zeros(self.shape)
                buckets.charge = self.zeros(self.shape)
                buckets.count = self.zeros(self.shape)
                buckets.offsets = self.zeros((self.boxes, 4), wp.int32)
                buckets.thread_counts = self.zeros(
                    (self.boxes, 3 * v3.BOX_BLOCK_DIM), wp.int32
                )
                if (mask >> 8) == 2:
                    gatti_launches = [
                        (
                            v3.row_hazards_gatti_prefix,
                            self.shape,
                            [self.state, race, forcing, transport, sg_last],
                        ),
                        (
                            v3.row_hazards_gatti_bucketed_tiled,
                            [self.boxes, self.slots],
                            [
                                self.state,
                                race,
                                forcing,
                                transport,
                                sg_last,
                                buckets,
                            ],
                            v3.ROW_BLOCK_DIM,
                        ),
                    ]
                elif (mask >> 8) == 0:
                    gatti_launches = [
                        (
                            v3.row_hazards_hardsphere_prefix,
                            self.shape,
                            [self.state, race, forcing, transport, sg_last],
                        ),
                        (
                            v3.row_hazards_hardsphere_bucketed_tiled,
                            [self.boxes, self.slots],
                            [
                                self.state,
                                race,
                                forcing,
                                transport,
                                sg_last,
                                buckets,
                            ],
                            v3.ROW_BLOCK_DIM,
                        ),
                    ]
                else:
                    gatti_launches = [
                        (
                            v3.row_hazards_charged_prefix,
                            self.shape,
                            [
                                self.state,
                                race,
                                forcing,
                                mask,
                                transport,
                                sg_last,
                            ],
                        ),
                        (
                            v3.row_hazards_charged_bucketed_tiled,
                            [self.boxes, self.slots],
                            [
                                self.state,
                                race,
                                forcing,
                                mask,
                                transport,
                                sg_last,
                                buckets,
                            ],
                            v3.ROW_BLOCK_DIM,
                        ),
                    ]
                row_launches = [
                    (
                        v3.pack_charge_buckets_tiled,
                        [self.boxes],
                        [self.state, race, transport, buckets],
                        v3.BOX_BLOCK_DIM,
                    ),
                    *gatti_launches,
                    (
                        v3.row_hazards_charged_fallback_tiled,
                        [self.boxes, (self.slots + 15) // 16],
                        [self.state, race, forcing, mask],
                        v3.ROW_BLOCK_DIM,
                    ),
                ]
            elif unit and (mask & ~0xD) == 0 and mask != 0:
                n_rblk = (self.slots + 3) // 4
                row_launches = [
                    (
                        v3.row_hazards_additive_neutral_prefix,
                        self.shape,
                        [self.state, race, forcing, mask, transport, sg_last],
                    ),
                    (
                        v3.row_hazards_additive_neutral_4rows_tiled,
                        [self.boxes, n_rblk],
                        [self.state, race, forcing, mask, transport, sg_last],
                        v3.ROW_BLOCK_DIM,
                    ),
                    (
                        v3.row_hazards_general_fallback_tiled,
                        [self.boxes, (self.slots + 15) // 16],
                        [
                            self.state,
                            race,
                            forcing,
                            mask,
                            capture,
                            transport,
                        ],
                        v3.ROW_BLOCK_DIM,
                    ),
                ]
            else:
                row_launches = [
                    (
                        opt_col.row_hazards_general_tiled,
                        [self.boxes, self.slots],
                        [
                            self.state,
                            race,
                            forcing,
                            mask,
                            capture,
                            transport,
                        ],
                        opt_col.ROW_BLOCK_DIM,
                    )
                ]
            mean_settling = (
                mask & SEDIMENTATION_SP2016_MECHANISM_FLAG
            ) != 0 and override < 0.0
            is_additive_neutral = (mask & ~0xD) == 0 and mask != 0
            is_charged_only = (
                mask & 0xFF
            ) == CHARGED_HARD_SPHERE_MECHANISM_FLAG
            if unit and mask == BROWNIAN_MECHANISM_FLAG:
                loop_launch = (
                    opt_col.multi_event_brownian_tiled,
                    [self.boxes],
                    [
                        self.state,
                        self.live.particles.density,
                        race,
                        forcing,
                        transport,
                        self.keys,
                        self.counters,
                        self.duration,
                        process.statistical_max_events,
                        process.statistical_max_pair_evaluations,
                        col_scratch,
                        row_recompute,
                        sg_last,
                        slice_sums,
                    ],
                    opt_col.BOX_BLOCK_DIM,
                )
            elif unit and is_charged_only:
                loop_launch = (
                    v3.multi_event_charged_tiled,
                    [self.boxes],
                    [
                        self.state,
                        self.live.particles.density,
                        race,
                        forcing,
                        mask,
                        transport,
                        self.keys,
                        self.counters,
                        self.duration,
                        process.statistical_max_events,
                        process.statistical_max_pair_evaluations,
                        col_scratch,
                        row_recompute,
                        sg_last,
                        slice_sums,
                    ],
                    opt_col.BOX_BLOCK_DIM,
                )
            elif unit and is_additive_neutral:
                loop_launch = (
                    v3.multi_event_additive_neutral_tiled,
                    [self.boxes],
                    [
                        self.state,
                        self.live.particles.density,
                        race,
                        forcing,
                        mask,
                        mean_settling,
                        transport,
                        self.keys,
                        self.counters,
                        self.duration,
                        process.statistical_max_events,
                        process.statistical_max_pair_evaluations,
                        col_scratch,
                        row_recompute,
                        sg_last,
                        slice_sums,
                    ],
                    opt_col.BOX_BLOCK_DIM,
                )
            else:
                loop_launch = (
                    opt_col.pipeline_general_races_tiled,
                    [self.boxes],
                    [
                        self.state,
                        self.live.particles.density,
                        race,
                        forcing,
                        mask,
                        capture,
                        transport,
                        self.keys,
                        self.counters,
                        self.duration,
                        process.statistical_max_events,
                        process.statistical_max_pair_evaluations,
                        override,
                        col_scratch,
                        row_recompute,
                        slice_sums,
                    ],
                    opt_col.BOX_BLOCK_DIM,
                )
            return self.operation(
                "collision",
                [
                    (
                        collision.validate_forcing,
                        self.boxes,
                        [forcing, self.status],
                    ),
                    (
                        opt_col.pipeline_compact_and_prepare_tiled,
                        [self.boxes],
                        [
                            self.state,
                            self.live.particles.density,
                            race,
                            forcing,
                            mask,
                            transport,
                            process.statistical_max_pair_evaluations,
                            override,
                            sg_last,
                        ],
                        opt_col.BOX_BLOCK_DIM,
                    ),
                    *row_launches,
                    (
                        opt_col.sum_hazards_tiled,
                        [self.boxes],
                        [race],
                        opt_col.BOX_BLOCK_DIM,
                    ),
                    loop_launch,
                    (
                        opt_col.finish_pipeline_status,
                        self.boxes,
                        [race],
                    ),
                ],
                reset=(race.events, race.elapsed, race.extent, race.row_rate),
            )
        inputs = [
            self.state,
            self.live.particles.density,
            race,
            forcing,
            mask,
            capture,
            int(resolved.algorithm_mode == "optimized"),
            self.keys,
            self.counters,
            self.duration,
            process.statistical_max_events,
            process.statistical_max_pair_evaluations,
            override,
        ]
        return self.operation(
            "collision",
            [
                (
                    collision.validate_forcing,
                    self.boxes,
                    [forcing, self.status],
                ),
                (collision.run_statistical_races, self.boxes, inputs),
            ],
            reset=(race.events, race.elapsed, race.extent),
        )

    def ion_events(self, coupling):
        """Advance explicit LF2013 events on the same weighted cohorts."""
        from particula.dynamics.ions.attachment_table import (
            centered_attachment_tables,
        )
        from particula.gpu.statistical_ions import (
            _advance,
            _IonArrays,
            validate_ion_targets,
        )

        config = coupling.kinetics
        arrays = _IonArrays()
        for name in ("mass", "count", "charge", "origin"):
            setattr(arrays, name, getattr(self.state, name))
        arrays.pools = self.trial.pools
        arrays.keys = self.keys
        arrays.counters = self.counters
        arrays.volume = self.live.particles.volume
        arrays.density = self.live.particles.density
        arrays.ledger = self.zeros((self.boxes, 4))
        prefix = self.zeros((self.boxes, 2 + 2 * self.slots))
        tables = self.upload(centered_attachment_tables())
        if getattr(config, "algorithm_mode", "optimized") == "optimized":
            from particula.gpu.kernels import _statistical_ions_opt as ion_opt

            cached_radius = self.zeros(self.shape)
            cached_attach = self.zeros((*self.shape, 2))
            slice_w = self.zeros((self.boxes, ion_opt.BLOCK_DIM, 2))
            super_w = self.zeros((self.boxes, ion_opt.SUPER_DIM, 2))
            ion_launch = (
                ion_opt.advance_ions_optimized_tiled,
                [self.boxes],
                [
                    arrays,
                    *coupling.ions.columns,
                    self.duration,
                    config.production_rate,
                    config.recombination,
                    ("reject", "lower", "upper").index(config.omitted),
                    config.max_events,
                    tables,
                    prefix,
                    cached_radius,
                    cached_attach,
                    slice_w,
                    super_w,
                    self.status,
                ],
                ion_opt.BLOCK_DIM,
            )
        else:
            inputs = [
                arrays,
                *coupling.ions.columns,
                self.duration,
                config.production_rate,
                config.recombination,
                ("reject", "lower", "upper").index(config.omitted),
                config.max_events,
                tables,
                prefix,
                self.status,
            ]
            ion_launch = (_advance, self.boxes, inputs)
        launches = [
            (
                validate_ion_targets,
                self.shape,
                [arrays, *coupling.ions.columns, self.status],
            ),
            ion_launch,
        ]
        if config.cleanup:
            launches.append((kernels.cleanup, self.boxes, [arrays.pools]))
        return self.operation("ions", launches, reset=(arrays.ledger,))

    def bind(self, processes, state, coupling):
        """Construct one launch sequence per native event or transport stage."""
        operations = {}
        for process in processes:
            family = type(process)
            if family is Nucleation:
                operations[family] = self.source(
                    process, state.gas, state.particles
                )
            elif family is Coagulation:
                operations[family] = self.collide(process)
            elif family in (WallLoss, Dilution):
                operations[family] = self.sink(process)
        tail = []
        if coupling.kinetics is not None:
            tail.append(self.ion_events(coupling))
        if coupling.exchange is not None:
            ids = state.particles.box_ids
            matrix = coupling.exchange.matrix(ids, self.duration)
            order = np.argsort(ids).astype(np.int32)
            tail.append(
                self.operation(
                    "exchange",
                    [
                        (
                            kernels.exchange,
                            self.boxes,
                            [
                                self.live,
                                self.trial,
                                self.upload(order),
                                self.upload(matrix),
                                self.failure,
                            ],
                        )
                    ],
                    transport=True,
                )
            )
        return operations, tail
