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
            self.counters,
            self.next_origin,
        ) = side
        self.trial = _scratch(self.live)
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

    def operation(self, name, launches, *, reset=(), transport=False, role=1):
        """Freeze array references for uncaptured and graph execution."""
        trial = _fields(self.trial)
        live = _fields(self.live)
        if transport:
            trial += (self.trial.pools,)
            live += (self.live.pools,)
        else:
            launches.insert(
                0,
                (
                    kernels.gather,
                    self.shape,
                    [
                        self.live,
                        self.state,
                        self.point,
                        self.radius,
                        self.effective,
                        self.status,
                        name == "collision",
                        self.next_origin,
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
                        self.next_origin,
                        self.status,
                        self.failure,
                    ],
                )
            )
        clear = (*trial, self.status, *reset)

        def enqueue():
            """Launch the complete stage without allocations or host reads."""
            for array in clear:
                array.zero_()
            for kernel, shape, inputs in launches:
                wp.launch(kernel, shape, inputs=inputs, device=self.device)
            for target, source in zip(live, trial, strict=True):
                wp.copy(target, source)

        return PreparedOperation(
            "statistical." + name,
            enqueue,
            (live, clear, launches),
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
        from particula.gpu.statistical_loss import _chamber

        dilution = validate_process(process)
        chamber = _chamber(process, dilution)
        depth = self.zeros(self.shape)
        starts = self.zeros(self.shape, wp.uint64)
        stochastic = int(process.statistical_survival == "binomial")
        state = self.state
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
                    [state.count, depth, self.counters, starts, self.status],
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
        if dilution is not None:
            for amount in (self.gas.concentration, self.live.pools):
                if amount.size:
                    launches.append(
                        (
                            kernels.attenuate,
                            amount.shape,
                            [amount, dilution * self.duration],
                        )
                    )
        return self.operation("loss", launches)

    def collide(self, process):
        """Bind the exact weighted full-pair law and per-parcel work bounds."""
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
        from particula.gpu.kernels._coagulation_config import (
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
        arrays.pools = self.live.pools
        arrays.keys = self.keys
        arrays.counters = self.counters
        arrays.volume = self.live.particles.volume
        arrays.density = self.live.particles.density
        arrays.ledger = self.zeros((self.boxes, 4))
        prefix = self.zeros((self.boxes, 2 + 2 * self.slots))
        inputs = [
            arrays,
            *coupling.ions.columns,
            self.duration,
            config.production_rate,
            config.recombination,
            ("reject", "lower", "upper").index(config.omitted),
            config.max_events,
            self.upload(centered_attachment_tables()),
            prefix,
            self.status,
        ]
        launches = [
            (
                validate_ion_targets,
                self.shape,
                [arrays, *coupling.ions.columns, self.status],
            ),
            (_advance, self.boxes, inputs),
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
