"""Prepare and resume fixed-capacity statistical split cycles."""

from copy import deepcopy

import numpy as np
import warp as wp

from particula.dynamics import (
    Coagulation,
    Dilution,
    DilutionStrategy,
    MassCondensation,
    Nucleation,
)
from particula.dynamics.chemistry.process import GasChemistry
from particula.dynamics.chemistry.statistical import StatisticalChemistry
from particula.dynamics.chemistry.statistical_adapter import (
    get_chemistry_registry,
)
from particula.execution.cpu_configuration import cpu_process_identity
from particula.execution.statistical_coupling import (
    StatisticalCoupling,
    _can_change_precursor,
)
from particula.execution.statistical_endpoints import (
    StatisticalPipeline,
    _has_completed_cycle,
    _validate_endpoint_counts,
    build_endpoints,
    initial_side,
)
from particula.gpu.statistical_pipeline import StatisticalWorkspace

_NODE_TYPES = (MassCondensation, StatisticalChemistry, GasChemistry)


def _check_controls(selected, state, coupling):
    """Validate fixed solver, forcing and bounded device work controls."""
    collision = selected.get(Coagulation)
    growth = selected.get(MassCondensation)
    if collision is not None:
        from particula.execution.prepared_statistical_coagulation import (
            _get_plan,
        )

        _get_plan(collision)
        if (
            collision.statistical_max_events > np.iinfo(np.int32).max
            or collision.statistical_max_pair_evaluations
            > np.iinfo(np.int64).max
        ):
            raise ValueError("statistical collision limits exceed device range")
    if growth is not None:
        from particula.dynamics.condensation.condensation_strategies import (
            CondensationLatentHeat,
        )

        strategy = growth.condensation_strategy
        if coupling.kinetics and isinstance(strategy, CondensationLatentHeat):
            raise ValueError("LF2013 requires fixed temperature")
    if (
        coupling.kinetics
        and coupling.kinetics.max_events >= np.iinfo(np.int32).max
    ):
        raise ValueError("statistical ion event limit exceeds device range")
    if Dilution in selected:
        from particula.execution.prepared_processes import _plan_dilution

        _plan_dilution(selected[Dilution], state)
    if Nucleation in selected:
        from particula.execution.prepared_nucleation import source_plan

        source_plan(
            selected[Nucleation], state.gas.name, state.particles.n_boxes
        )


def _writes_precursor(process, gas, lane):
    """Exclude disabled reactions before deferring a device domain check."""
    if type(process) is GasChemistry:
        bound = process.bound
        if lane not in bound.indices:
            return False
        column = bound.indices.index(lane)
        rows = bound.stoichiometry
    elif type(process) is StatisticalChemistry:
        bound = process.bound.reactions
        column = lane
        rows = bound.net
    else:
        return _can_change_precursor(process, gas, lane)
    # None denotes a rate supplied at runtime, not a disabled reaction.
    return any(
        row[column] and parameters[0] != 0
        for row, parameters in zip(rows, bound.parameters, strict=True)
    )


def _has_precursor_writer(processes, gas):
    """Check the single birth stage against its ordered predecessors."""
    for index, process in enumerate(processes):
        if type(process) is Nucleation:
            lane = process.source_config.precursor_index
            return lane < gas.n_species and any(
                _writes_precursor(earlier, gas, lane)
                for earlier in processes[:index]
            )
    return False


def _plan(processes, state, coupling, dt, *, resuming=False):
    """Admit exact native leaves and one occurrence of each process family."""
    selected = {type(item): item for item in processes}
    if (
        set(selected) == {GasChemistry}
        and coupling.kinetics is None
        and coupling.exchange is None
    ):
        raise ValueError(
            "gas-only chemistry uses the native statistical node owner"
        )
    if not selected or len(selected) != len(processes):
        raise ValueError(
            "prepared execution supports one occurrence per family"
        )
    from particula.execution.prepared_processes import statistical_capabilities

    if any(not statistical_capabilities(p).resident for p in processes):
        raise NotImplementedError(
            "statistical pipeline requires fixed growth without "
            "ventilation and full_pairs coagulation"
        )
    # Only prepared condensation installs a thermodynamic refresh operation.
    coupling.validate(
        state,
        processes,
        dt,
        refresh_available=MassCondensation in selected,
        resuming=resuming and _has_precursor_writer(processes, state.gas),
    )
    _check_controls(selected, state, coupling)
    registry = None
    if StatisticalChemistry in selected or GasChemistry in selected:
        registry = get_chemistry_registry(
            selected.get(StatisticalChemistry), selected.get(GasChemistry)
        )
    native = tuple(item for item in processes if type(item) in _NODE_TYPES)
    # A zero-rate native plan supplies the resident session and checkpoint
    # schema in event-only cycles. Its operation is never scheduled.
    return native or (Dilution(DilutionStrategy(0.0)),), registry, selected


def _gated_precursor(selected):
    """Supply the event source's gate before the inner node plan refreshes."""
    source = selected.get(Nucleation)
    if source is not None:
        config = source.source_config
        if config.strategy.validity_domain.saturation is not None:
            return int(config.precursor_index)
    return -1


def _attach(owner, state, processes, coupling, arrays, signature):
    """Install event stages in caller order before capture or execution."""
    try:
        with owner._scope():
            side = tuple(
                wp.array(array, device=owner.device.native, copy=True)
                for array in arrays
            )
            workspace = StatisticalWorkspace(owner, side)
            events, tail = workspace.bind(processes, state, coupling)
            refresh = owner._refresh
            native = [op for op in owner._operations if op is not refresh]
            source = next((p for p in processes if type(p) is Nucleation), None)
            clock = [native.pop()] if owner._clock is not None else []
            operations = []
            for process in processes:
                family = type(process)
                if refresh and family in (
                    Nucleation,
                    StatisticalChemistry,
                    GasChemistry,
                ):
                    operations.append(refresh)
                operations.append(
                    events[family] if family in events else native.pop(0)
                )
            if refresh:
                operations.append(refresh)
            owner._operations = (
                tuple(operations + tail + clock) if owner.time_step else ()
            )
            owner._pipeline = StatisticalPipeline(
                state,
                coupling,
                signature,
                side,
                deepcopy(source),
                _has_precursor_writer(processes, state.gas),
            )
            owner._particle_start_clocks = tuple(
                box.clock for box in state.particles.boxes
            )
        return owner
    except BaseException:
        owner.close()
        raise


def prepare_pipeline(
    processes,
    aerosol,
    device,
    dt,
    time,
    seed,
    logical_ids,
    reduction,
    coupling,
    capacity,
):
    """Prepare shared endpoint state once, including dormant event slots."""
    from particula.execution.prepared import prepare_simulation

    if coupling is None:
        coupling = StatisticalCoupling()
    if type(coupling) is not StatisticalCoupling:
        raise TypeError("expected StatisticalCoupling")
    native, registry, selected = _plan(processes, aerosol, coupling, dt)
    from particula import _cpu_batch

    state = _cpu_batch.detached(aerosol)
    coupling = deepcopy(coupling)
    nodes, labels = build_endpoints(
        state,
        selected.get(MassCondensation),
        selected.get(Coagulation),
        capacity,
    )
    arrays = initial_side(labels, state.particles, coupling, seed, logical_ids)
    signature = tuple(map(cpu_process_identity, processes))
    effective_reduction = reduction
    growth = selected.get(MassCondensation)
    if (
        effective_reduction == "auto"
        and growth is not None
        and getattr(growth, "algorithm_mode", "optimized") == "optimized"
        and nodes.particles.n_particles >= 64
        and wp.get_device(device.native).is_cuda
    ):
        effective_reduction = "chunked"
    owner = prepare_simulation(
        native,
        nodes,
        device=device.native,
        time_step=dt,
        time=time,
        root_seed=seed,
        logical_box_ids=logical_ids,
        process_registry=registry,
        condensation_reduction=effective_reduction,
        _statistical_precursor=_gated_precursor(selected),
    )
    return _attach(owner, state, processes, coupling, arrays, signature)


def validate_pipeline(saved):
    """Validate metadata against authoritative resident bytes before upload."""
    from particula.execution.checkpoint import _preflight_restart
    from particula.execution.checkpoint_extensions import validate_envelope
    from particula.execution.prepared_checkpoint import _host_state
    from particula.execution.prepared_types import SimulationCheckpoint

    inner = saved.inner
    if (
        type(inner) is not SimulationCheckpoint
        or inner.statistical_template is not None
    ):
        raise ValueError("invalid statistical pipeline checkpoint")
    validate_envelope(inner)
    restart = _preflight_restart(inner.resident, inner.resident.device)
    host = _host_state(inner.resident, restart.primary)
    state, coupling = StatisticalCoupling.unpack(saved.template, saved.identity)
    particles = state.particles
    slots = host.particles.population.shape[1] // 2
    boxes = particles.n_boxes
    expected = (
        ((boxes, slots, 5), np.int64),
        ((boxes, 3), np.float64),
        ((boxes,), np.uint64),
        ((boxes,), np.uint64),
        ((1,), np.int64),
    )
    for array, (shape, dtype) in zip(saved.side, expected, strict=True):
        if (
            type(array) is not np.ndarray
            or array.shape != shape
            or array.dtype != dtype
        ):
            raise ValueError("invalid statistical continuation shape or dtype")
    labels, pools, keys, _, next_origin = saved.side
    if (
        not np.array_equal(host.particles.volume, particles.volume)
        or not np.array_equal(
            host.particles.density, np.r_[particles.density, 1000.0]
        )
        or host.particles.population.shape != (boxes, 2 * slots)
        or len(np.unique(keys)) != boxes
        or not np.all(np.isfinite(pools))
        or np.any(pools < 0)
        or np.any(pools > 2**52)
        or (coupling.ions is None and np.any(pools))
        or not np.array_equal(host.gas.name, state.gas.name)
    ):
        raise ValueError("invalid statistical continuation identity")
    _validate_labels(particles, host.particles, labels, slots, next_origin[0])
    state.gas = host.gas
    state.environment = host.environment
    return state, coupling


def _validate_labels(particles, nodes, labels, slots, next_origin):
    """Check endpoint counts, charges and origins against the fitted layout."""
    from particula.particles.statistical_exchange import _get_exchange_packets

    packets = _get_exchange_packets(particles)
    highest = max(
        int(packet["exchange_origin"].max(initial=0)) for packet in packets
    )
    if next_origin <= highest:
        raise ValueError("invalid statistical product origin counter")
    for index, box in enumerate(particles.boxes):
        counts = nodes.population[index].reshape(-1, 2)
        occupied = counts > 0
        _validate_endpoint_counts(counts, occupied, labels[index, :, 4])
        live = occupied.any(1)
        charge = nodes.charge[index].reshape(-1, 2)
        if (
            np.any(charge[occupied] != np.trunc(charge[occupied]))
            or np.any(np.abs(charge[occupied]) > 2**53)
            or np.any(occupied.all(1) & (charge[:, 0] != charge[:, 1]))
        ):
            raise ValueError("invalid statistical endpoint charge")
        row, group, draws, resolution, origins = labels[index, live].T
        if np.any(
            (row < -3)
            | (row >= len(box.weight))
            | (group < -1 - particles.n_boxes * slots)
            | ((group < -1) & (row != -3))
            | (group >= slots)
            | ((group < 0) != (row < 0))
            | (origins < 0)
            | (origins >= next_origin)
            | ((group == -1) & (origins <= highest))
            | (draws < 1)
            | (resolution < 1)
        ):
            raise ValueError("invalid statistical continuation labels")
        active_charge = charge[live][
            np.arange(len(row)), (~occupied[live, 0]).astype(int)
        ]
        _validate_subgroups(
            packets, index, slots, row, group, active_charge, origins
        )


def _validate_subgroups(packets, index, slots, row, group, charge, origins):
    """Check local and transferred flanks against their fitted donors."""
    # A negative key below -1 encodes the original box and subgroup.
    # Exact point products (-1) have no parent in the fitted template.
    donor, source = np.divmod(-2 - group, slots)
    donor[group >= 0] = index
    source[group >= 0] = group[group >= 0]
    for box in np.unique(donor[group != -1]):
        selected = (donor == box) & (group != -1)
        local = selected & (row >= 0)
        packet = packets[box]
        if (
            np.any(source[selected] >= len(packet["row"]))
            or np.any(packet["row"][source[local]] != row[local])
            or np.any(packet["charge"][source[selected]] != charge[selected])
            or np.any(
                packet["exchange_origin"][source[selected]] != origins[selected]
            )
        ):
            raise ValueError("statistical checkpoint subgroup changed")


def resume_pipeline(processes, saved, backend, device):
    """Restore canonical primaries and event counters on the exact device."""
    from particula._cpu_batch import duration
    from particula.execution.prepared_checkpoint import resume_simulation

    if tuple(map(cpu_process_identity, processes)) != saved.signature:
        raise ValueError("statistical pipeline configuration changed")
    state, coupling = validate_pipeline(saved)
    dt = duration(saved.inner.time_step, 1)
    native, registry, selected = _plan(
        processes,
        state,
        coupling,
        dt,
        resuming=_has_completed_cycle(saved.inner.resident, dt),
    )
    owner = resume_simulation(
        native,
        saved.inner,
        backend=backend,
        device=device,
        process_registry=registry,
        _statistical_precursor=_gated_precursor(selected),
    )
    return _attach(
        owner, state, processes, coupling, saved.side, saved.signature
    )
