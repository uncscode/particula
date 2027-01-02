"""Bind fitted statistical shapes to native condensation solvers."""

import json
from copy import copy
from dataclasses import dataclass
from io import BytesIO
from numbers import Integral
from zipfile import ZIP_STORED, ZipFile

import numpy as np

from particula.aerosol import Aerosol
from particula.particles._statistical import packet_ops
from particula.particles._statistical.condensation_shape import (
    _get_condensation_shape,
    _get_initial_cloud_allocation,
    _get_shape_packet,
    _refine_flanks,
    _validate_shape,
    compress_shape_packet,
)
from particula.particles.particle_data import ParticleData
from particula.particles.statistical_exchange import _get_rebuilt_origins
from particula.particles.statistical_particle_data import (
    StatisticalParticleBox,
    StatisticalParticleData,
)
from particula.runnable import _bind_cycle_clocks, _cycle_clock


def _get_growth_origins(template, index, groups, quadrature):
    """Map surviving integration groups back to their exchange origins.

    Row quadrature sorts by row and charge and can combine several source
    subgroups. Only a genuinely combined class needs a new identity.
    """
    packet = template.boxes[index].packet
    if "exchange_origin" not in packet:
        return None
    if quadrature == "row":
        _, source, sizes = np.unique(
            np.column_stack((packet["row"], packet["charge"])),
            axis=0,
            return_index=True,
            return_counts=True,
        )
        source[sizes > 1] = len(packet["row"])
        groups = source[groups]
    return _get_rebuilt_origins(template, index, groups)


def _get_distinct_nodes(packet):
    """Map active endpoints to distinct physical states within a subgroup.

    Args:
        packet: Material masses (kg) and multiplicities of triangle endpoints.

    Returns:
        First endpoint of each distinct state in stable encounter order, and
        the corresponding physical-node index for every positive endpoint.
    """
    active = np.flatnonzero(packet["node_count"].ravel() > 0)
    values = packet["node_mass"].reshape(-1, len(packet["rho"]) + 1)[active]
    # Valid subgroup indices fit in int64. Mixing uint64 with signed mass
    # bits would promote the key to float64 and merge adjacent masses.
    group = packet["edge_group"][active // 2].astype(np.int64, copy=False)
    identities = np.column_stack((group, values.view(np.int64)))
    _, first, inverse = np.unique(
        identities, axis=0, return_index=True, return_inverse=True
    )
    order = np.argsort(first)
    return active[first[order]], np.argsort(order)[inverse]


@dataclass
class StatisticalCondensationLayout:
    """Index of the positive shape-function nodes used by the physical solver.

    The gas solver receives physical counts, air volume, elementary charges
    and member masses in dry material order with a final liquid-water column.
    Node count depends on occupied ranks and flanks, never resolved sample size.
    """

    template: StatisticalParticleData
    packets: tuple
    indices: tuple
    node_index: tuple
    water_index: int
    flank_intervals: int
    quadrature: str = "flank"

    @classmethod
    def from_particles(
        cls,
        particles,
        *,
        water_index=None,
        flank_intervals=1,
        quadrature="flank",
    ):
        """Pack independent, positive-weight shape nodes in fixed box storage.

        Args:
            particles: Native statistical population (including buffer rows).
            water_index: Solver material lane for liquid water, default last.
            flank_intervals: Minimum integration intervals per fitted flank.
            quadrature: Node-compression mode: ``"flank"`` (rank-coarsened
                subgroup flanks, default), ``"rank"`` (all distinct fitted
                chemistry ranks), ``"subgroup"`` (one node per
                subgroup), or ``"row"`` (one node per ``(row, charge)`` class).

        Returns:
            Detached layout and a native weighted-node ParticleData. Idle slots
            pad unequal boxes; all physical node arrays have float64 precision.

        Raises:
            ValueError: An input or quadrature setting is invalid, the
                requested refinement leaves too little count for a live
                endpoint, or a solver node's physical count overflows.
        """
        particles.validate_representation()
        if quadrature not in ("flank", "rank", "subgroup", "row"):
            raise ValueError(
                "quadrature must be 'flank', 'rank', 'subgroup' or 'row'"
            )
        if water_index is None:
            water_index = particles.n_species
        if (
            isinstance(water_index, bool)
            or not isinstance(water_index, Integral)
            or not 0 <= water_index <= particles.n_species
        ):
            raise ValueError(
                "statistical water index is outside the material order"
            )
        material_order = np.insert(
            np.arange(particles.n_species), water_index, particles.n_species
        )
        template = particles.copy()

        def _build_packet(box):
            """Decode one packet, preserving chemistry ranks when requested."""
            shape = _get_condensation_shape(
                box.packet, max_ranks=None if quadrature == "rank" else 1
            )
            if quadrature in ("subgroup", "row"):
                shape = compress_shape_packet(shape, mode=quadrature)
            return _refine_flanks(
                shape, flank_intervals, row_weights=box.weight
            )

        packets = tuple(_build_packet(box) for box in template.boxes)
        indices, node_index = zip(
            *(_get_distinct_nodes(packet) for packet in packets), strict=True
        )
        slots = max(1, max(map(len, indices)))
        masses = np.zeros((particles.n_boxes, slots, particles.n_species + 1))
        population = np.zeros((particles.n_boxes, slots))
        charge = np.zeros_like(population)
        for index, (box, packet, active) in enumerate(
            zip(template.boxes, packets, indices, strict=True)
        ):
            size = len(active)
            group = packet["edge_group"][active // 2]
            masses[index, :size] = packet["node_mass"].reshape(
                -1, particles.n_species + 1
            )[active]
            counts = packet["node_count"]
            live = counts > 0
            mapping = node_index[index]
            weight = box.weight[packet["row"][group]]
            with np.errstate(over="ignore"):
                physical = (
                    np.bincount(mapping, weights=counts[live], minlength=size)
                    * weight
                )
                overflow = ~np.isfinite(physical)
                if overflow.any():
                    # Flattening coincident endpoints changes the addition
                    # order. Retry only overflowing nodes in packet order,
                    # adding both ends of each flank before combining flanks.
                    owner = np.full(counts.shape, -1, dtype=int)
                    owner[live] = mapping
                    paired = (owner[:, 0] == owner[:, 1]) & live[:, 0]
                    grouped = counts.copy()
                    grouped[paired, 0] = counts[paired].sum(1)
                    grouped[paired, 1] = 0
                    retry = np.bincount(
                        mapping, weights=grouped[live], minlength=size
                    )
                    physical[overflow] = retry[overflow] * weight[overflow]
                    if not np.isfinite(physical).all():
                        raise ValueError(
                            "nonfinite statistical node population"
                        )
            population[index, :size] = physical
            charge[index, :size] = packet["charge"][group]
        nodes = ParticleData(
            masses=masses[:, :, material_order],
            population=population,
            charge=charge,
            density=np.r_[particles.density, 1000.0][material_order],
            volume=particles.volume.copy(),
            distribution_type="particle_resolved",
        )
        return cls(
            template,
            packets,
            indices,
            node_index,
            int(water_index),
            int(flank_intervals),
            quadrature,
        ), nodes

    def to_bytes(self):
        """Serialize the immutable statistical template for prepared restart.

        Returns:
            NPZ bytes with the original source layout and continuation state.
        """
        from particula.particles.statistical_archive import (
            _pack_statistical_state,
        )

        header, arrays = _pack_statistical_state(self.template)
        stream = BytesIO()
        header["water_index"] = self.water_index
        header["flank_intervals"] = self.flank_intervals
        header["quadrature"] = self.quadrature
        np.savez(stream, header=json.dumps(header), **arrays)
        return stream.getvalue()

    @classmethod
    def from_bytes(cls, payload, current, *, require_initial=False):
        """Restore and cross-check shape ownership against resident node state.

        Args:
            payload: Immutable template archive bytes.
            current: Native solver nodes saved by the checkpoint.
            require_initial: Require exact initial masses, charges and counts
                in every slot. Adaptive solvers store the bound initial nodes
                separately from their current integration coordinates.

        Returns:
            Verified shape mapping for continued integration.
        """
        from particula.particles.statistical_archive import (
            _unpack_statistical_state,
        )

        with ZipFile(BytesIO(payload)) as container:
            entries = container.infolist()
            if any(
                entry.compress_type != ZIP_STORED for entry in entries
            ) or sum(entry.file_size for entry in entries) > len(payload):
                raise ValueError("invalid statistical template storage")
        with np.load(BytesIO(payload), allow_pickle=False) as archive:
            header = json.loads(archive["header"].item())
            source = _unpack_statistical_state(
                header,
                {key: archive[key] for key in archive.files if key != "header"},
            )
        layout, initial = cls.from_particles(
            source,
            water_index=header["water_index"],
            flank_intervals=header["flank_intervals"],
            quadrature=header.get("quadrature", "flank"),
        )
        if (
            current.distribution_type != initial.distribution_type
            or current.masses.shape != initial.masses.shape
            or not np.array_equal(current.volume, initial.volume)
            or not np.array_equal(current.density, initial.density)
        ):
            raise ValueError("statistical checkpoint node layout differs")
        if require_initial and (
            not np.array_equal(current.masses, initial.masses)
            or not np.array_equal(current.population, initial.population)
            or not np.array_equal(current.charge, initial.charge)
        ):
            raise ValueError("statistical checkpoint initial nodes differ")
        live = current.population > 0
        if not np.array_equal(
            current.population[live], initial.population[live]
        ) or not np.array_equal(current.charge[live], initial.charge[live]):
            raise ValueError("statistical checkpoint node ownership differs")
        return layout

    def restore(self, nodes, elapsed, *, allow_retirement=True):
        """Assemble an owned statistical snapshot from the advanced nodes.

        Args:
            nodes: Updated native node fields with retirement already applied.
            elapsed: Physical seconds advanced since the layout was bound.
            allow_retirement: Whether completely evaporated endpoints
                (zero dry and water mass with zero count) may retire. Fixed-step
                condensation allows retirement; adaptive ODE solvers preserve
                their active coordinate domain and pass False.

        Returns:
            Native statistical particles with parcel-local deformed flanks.
            Empty flanks, subgroups and rows retire when allowed. Dry-free
            water-only survivors remain active with zero dry diameter.
            Surviving row identities, roles and multiplicities retain their
            original meaning.
        """
        restored_boxes = []
        dry_lanes = np.delete(np.arange(nodes.n_species), self.water_index)
        canonical = np.r_[dry_lanes, self.water_index]
        for index, (template_box, packet, active) in enumerate(
            zip(self.template.boxes, self.packets, self.indices, strict=True)
        ):
            size = len(active)
            # Validate padding slots are untouched and mapped slots obey the
            # retirement / positive-mass contract before updating packet arrays.
            if (
                np.any(nodes.population[index, size:] != 0)
                or np.any(nodes.masses[index, size:] != 0)
                or np.any(nodes.charge[index, size:] != 0)
            ):
                raise ValueError("statistical padding slots must remain zeroed")
            slot_alive = packet_ops.validate_node_slots(
                nodes.masses[index, :size],
                nodes.population[index, :size],
                nodes.charge[index, :size],
                allow_retirement=allow_retirement,
            )
            values = packet["node_mass"].copy()
            counts = packet["node_count"].copy()
            endpoints = np.flatnonzero(counts.ravel() > 0)
            node_index = self.node_index[index]
            values.reshape(-1, nodes.n_species)[endpoints] = nodes.masses[
                index, :size
            ][node_index][:, canonical]
            alive = slot_alive[node_index]
            counts.ravel()[endpoints[~alive]] = 0
            clock = _cycle_clock(self, index, elapsed)
            if clock is None:
                clock = template_box.clock + elapsed
            # A zero tendency preserves the exact fitted packet and decoder.
            if np.array_equal(values, packet["node_mass"]) and alive.all():
                owned_packet = {
                    k: v.copy() for k, v in template_box.packet.items()
                }
                box = StatisticalParticleBox(
                    packet=owned_packet,
                    weight=template_box.weight.copy(),
                    role=template_box.role.copy(),
                    row_ids=template_box.row_ids.copy(),
                    window=template_box.window,
                    diameter_gain=template_box.diameter_gain,
                    allocation=template_box.allocation.copy(),
                    clock=clock,
                    rng=template_box.rng.copy(),
                )
                box.validate(
                    self.template.n_species,
                    self.template.capacity,
                    self.template.buffer_capacity,
                )
                restored_boxes.append(box)
                continue
            edges = counts.sum(1) > 0
            if edges.all():
                kept_rows = np.arange(len(template_box.weight), dtype=int)
                row = packet["row"].copy()
                groups = np.arange(len(packet["row"]), dtype=int)
                edge_group = packet["edge_group"].copy()
                edge_mass = values
                edge_count = counts
                edge_draws = packet["draws"].copy()
                edge_resolution = packet["resolution"].copy()
            else:
                groups, edge_group = np.unique(
                    packet["edge_group"][edges], return_inverse=True
                )
                kept_rows, row = np.unique(
                    packet["row"][groups], return_inverse=True
                )
                edge_mass = values[edges]
                edge_count = counts[edges]
                edge_draws = packet["draws"][edges].copy()
                edge_resolution = packet["resolution"][edges].copy()
            allocation = template_box.allocation.copy()
            if not packet["controller"]:
                allocation[0] = _get_initial_cloud_allocation(
                    packet, template_box.weight
                )
            new_packet = _get_shape_packet(
                packet["registry"],
                packet["rho"],
                row,
                packet["charge"][groups].copy(),
                edge_group,
                edge_mass,
                edge_count,
                edge_draws,
                resolution=edge_resolution,
                controller=True,
                exchange_origin=_get_growth_origins(
                    self.template, index, groups, self.quadrature
                ),
            )
            box = StatisticalParticleBox(
                packet=new_packet,
                weight=template_box.weight[kept_rows].copy(),
                role=template_box.role[kept_rows].copy(),
                row_ids=template_box.row_ids[kept_rows].copy(),
                window=template_box.window,
                diameter_gain=template_box.diameter_gain,
                allocation=allocation,
                clock=clock,
                rng=template_box.rng.copy(),
            )
            # _get_shape_packet built the derived cache; verify invariants
            # directly without recomputing Gauss-Legendre moments twice.
            _validate_shape(
                new_packet, self.template.n_species, verify_cache=False
            )
            box._validate_live_state(
                len(kept_rows),
                self.template.capacity,
                self.template.buffer_capacity,
            )
            packet_ops.validate_physical_multiplicities(new_packet, box.weight)
            restored_boxes.append(box)
        particles = StatisticalParticleData.__new__(StatisticalParticleData)
        particles.boxes = tuple(restored_boxes)
        particles.species = self.template.species
        particles.volume = self.template.volume.copy()
        particles.capacity = self.template.capacity
        particles.buffer_capacity = self.template.buffer_capacity
        particles.box_ids = self.template.box_ids
        particles._validate_population(boxes_validated=True)
        return particles

    def get_row_rates(self, rates):
        """Sum node contributions to kg m⁻³ s⁻¹ by box, row and material.

        Args:
            rates: Native node rates already weighted per air volume.

        Returns:
            Occupied row contributions, zero padded through buffer capacity.
        """
        answer = np.zeros(
            (self.template.n_boxes, self.template.n_particles, rates.shape[-1])
        )
        for index, (packet, active) in enumerate(
            zip(self.packets, self.indices, strict=True)
        ):
            row = packet["row"][packet["edge_group"][active // 2]]
            np.add.at(answer[index], row, rates[index, : len(active)])
        return answer


def _validate_statistical_water_index(activity, water_index):
    """Check the wet material order of an activity law with a fixed water lane.

    Args:
        activity: Particle activity strategy in solver material order.
        water_index: Material lane containing liquid water.

    Raises:
        ValueError: The strategy expects water in a different lane.
    """
    from particula.particles.activity_strategies import (
        ActivityKappaParameter,
        ActivityNonIdealBinary,
    )

    required_water_index = water_index
    if isinstance(activity, ActivityNonIdealBinary):
        required_water_index = 0
    elif isinstance(activity, ActivityKappaParameter):
        required_water_index = activity.water_index
    if required_water_index != water_index:
        raise ValueError("statistical water index disagrees with activity")


def _validate_node_aerosol(process, aerosol):
    """Validate fixed growth inputs and return the liquid water lane."""
    from particula.aerosol_validation import validate_aerosol_structure

    validate_aerosol_structure(
        aerosol.particles, aerosol.gas, aerosol.environment
    )
    process._validate_gas_schema(aerosol.gas)
    strategy = process.condensation_strategy
    _check_fixed_strategy(strategy)
    water_index = process.statistical_water_index
    if water_index is None:
        water_index = aerosol.particles.n_species
    _validate_statistical_water_index(strategy.activity_strategy, water_index)
    if aerosol.fields.specs:
        raise NotImplementedError(
            "statistical condensation has no extension-field projection"
        )
    return water_index


def _get_node_aerosol(process, aerosol, *, quadrature="flank"):
    """Construct the solver's statistical-node view with detached gas forcing.

    Args:
        process: Fixed-step solver with material order and flank resolution.
        aerosol: Native aggregate containing fitted statistical particles.
        quadrature: Use "rank" to retain all chemistry ranks in coupled runs.

    Returns:
        Shape layout and native aerosol for fixed-step condensation.
    """
    water_index = _validate_node_aerosol(process, aerosol)
    layout, nodes = StatisticalCondensationLayout.from_particles(
        aerosol.particles,
        water_index=water_index,
        flank_intervals=process.statistical_flank_intervals,
        quadrature=quadrature,
    )
    return layout, Aerosol(
        particles=nodes,
        gas=aerosol.gas.copy(),
        environment=aerosol.environment.copy(),
    )


def get_adaptive_node_aerosol(
    aerosol, strategy, *, water_index=None, flank_intervals=1
):
    """Bind the initial statistical shape to weighted native ODE coordinates.

    The fixed-step and adaptive solvers use the same material order, parcel
    volumes and multiplicities. Binding only constructs their common inputs.
    The adaptive owner evaluates its continuous rates on those nodes and
    restores the statistical shape from accepted state when observed.

    Args:
        aerosol: Native aerosol with statistical particles and gas in kg/m³.
        strategy: Condensation law admitted by the calling adaptive solver.
        water_index: Liquid-water material lane, defaulting to the last lane.
        flank_intervals: Minimum number of integration intervals per flank.

    Returns:
        The immutable shape mapping and detached aerosol with physical node
        counts and member masses in kg in solver material order.
    """
    from particula.dynamics.particle_process import MassCondensation

    process = MassCondensation(
        strategy,
        statistical_water_index=water_index,
        statistical_flank_intervals=flank_intervals,
    )
    return _get_node_aerosol(process, aerosol)


def _check_fixed_strategy(strategy):
    """Require a native fixed-step condensation law before binding its nodes."""
    from particula.dynamics.condensation.condensation_strategies import (
        CondensationIsothermal,
        CondensationIsothermalStaggered,
        CondensationLatentHeat,
    )

    if (
        isinstance(strategy, CondensationLatentHeat)
        and strategy._has_ventilation
    ):
        raise NotImplementedError(
            "statistical condensation cannot bind ventilation to rebuilt nodes"
        )
    if type(strategy) not in (
        CondensationIsothermal,
        CondensationIsothermalStaggered,
        CondensationLatentHeat,
    ):
        raise NotImplementedError(
            "statistical particles require native fixed-step condensation"
        )


def _validate_gas_writer(aerosol):
    """Require independent statistical gas storage before detaching inputs."""
    _validate_statistical_writer(aerosol, "gas.concentration")


def _validate_statistical_writer(aerosol, writer):
    """Check original write ownership before detaching solver inputs.

    Args:
        aerosol: Caller-owned statistical boxes, gas and environment.
        writer: Destination field in the gas or environment.

    Raises:
        ValueError: The writer overlaps itself or other state, or is
            read-only.
    """
    from particula._array_validation import validate_writable_arrays

    fields = {"particles.volume": aerosol.particles.volume}
    fields.update(aerosol.fields.items())
    fields.update(aerosol.fields.transaction_arrays())
    for name in ("gas", "environment"):
        for key, value in vars(getattr(aerosol, name)).items():
            if isinstance(value, np.ndarray):
                fields[f"{name}.{key}"] = value
    for index, box in enumerate(aerosol.particles.boxes):
        for key, value in (*vars(box).items(), *box.packet.items()):
            if isinstance(value, np.ndarray):
                fields[f"box.{index}.{key}"] = value
    validate_writable_arrays(fields, (writer,))


def _staggered_nodes_coincide(process, layout, particles):
    """Check for newly identical solver nodes before another staggered stage.

    Args:
        process: Native condensation runnable.
        layout: Subgroup identities of the initially distinct nodes.
        particles: Current native node masses in kg per member.

    Returns:
        Whether rebinding is needed to preserve batch order and RNG draws.
    """
    from particula.dynamics.condensation.condensation_strategies import (
        CondensationIsothermalStaggered,
    )

    if not isinstance(
        process.condensation_strategy, CondensationIsothermalStaggered
    ):
        return False
    for box, (packet, indices) in enumerate(
        zip(layout.packets, layout.indices, strict=True)
    ):
        group = packet["edge_group"][indices // 2]
        identities = np.column_stack(
            (group, particles.masses[box, : len(indices)].view(np.int64))
        )
        if len(np.unique(identities, axis=0)) != len(indices):
            return True
    return False


def _stage_latent_heat(process):
    """Return a native runner and a callback to publish its latest energy."""
    from particula.dynamics.condensation.condensation_strategies import (
        CondensationLatentHeat,
    )
    from particula.dynamics.particle_process import (
        _condensation_stage,
        _uses_condensation_carry,
    )

    strategy = process.condensation_strategy
    if not isinstance(strategy, CondensationLatentHeat):
        return process, lambda: None

    # Keep both diagnostics private until reconstruction succeeds. A pickle
    # reduction can discard the running gas carry or return a live owner.
    # Custom execution hooks retain their usual copy protocol.
    native = _uses_condensation_carry(process)
    clone = _condensation_stage if native else copy
    runner = clone(process)
    runner.condensation_strategy = clone(strategy)
    if native:
        runner._staged_latent_heat = None

    def publish_energy():
        if native:
            process._record_latent_heat(runner._staged_latent_heat)
        else:
            process.last_latent_heat_energy = runner.last_latent_heat_energy
        strategy.last_latent_heat_energy = (
            runner.condensation_strategy.last_latent_heat_energy
        )

    return runner, publish_energy


def _execute_statistical(process, aerosol, time_step, sub_steps, context, time):
    """Advance a batch transactionally with the existing native CPU box loop.

    Latent heat (J per box) belongs to the last substep published with
    the reconstructed particles. Failed reconstruction leaves both the
    runnable and strategy diagnostics at their previous values.

    Args:
        process: Configured native mass condensation runnable.
        aerosol: Caller-owned statistical particle, gas and environment state.
        time_step: Total physical duration (s).
        sub_steps: Number of equal CPU steps.
        context: Optional CPU box RNG context.
        time: Starting physical time (s).

    Returns:
        The original aerosol with accepted substeps committed.
    """
    from particula._cpu_batch import duration
    from particula.box_process import validate_time

    step = duration(time_step, sub_steps)
    validate_time(time)
    if process.condensation_strategy.update_gases:
        _validate_gas_writer(aerosol)
    layout, physical = _get_node_aerosol(process, aerosol)
    _bind_cycle_clocks(aerosol, layout, "condensation")
    active_nodes = np.count_nonzero(physical.particles.population)
    accepted = 0

    runner, publish_energy = _stage_latent_heat(process)

    def publish():
        """Publish the successful stages since the most recent binding."""
        state = layout.restore(physical.particles, accepted * step)
        if process.condensation_strategy.update_gases:
            np.copyto(aerosol.gas.concentration, physical.gas.concentration)
        aerosol.particles.boxes = state.boxes
        publish_energy()

    for substep in range(sub_steps):
        try:
            runner.execute(
                physical, step, context=context, time=time + substep * step
            )
        except Exception:
            # A native substep is atomic. Earlier stages still belong to the
            # caller, including gas, particle clocks and advanced RNG streams.
            if step and accepted:
                publish()
            raise
        accepted += 1
        if step and substep + 1 < sub_steps:
            count = np.count_nonzero(physical.particles.population)
            if count != active_nodes or _staggered_nodes_coincide(
                process, layout, physical.particles
            ):
                publish()
                layout, physical = _get_node_aerosol(process, aerosol)
                active_nodes = np.count_nonzero(physical.particles.population)
                accepted = 0
    if step:
        publish()
    return aerosol


_ENTRY_POINTS = {
    "_get_node_aerosol": _get_node_aerosol,
    "_execute_statistical": _execute_statistical,
}
