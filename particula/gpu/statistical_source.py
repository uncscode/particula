"""Fixed-capacity statistical point sources on a selected Warp device."""

import json
from typing import no_type_check

import numpy as np
import warp as wp

from particula import _cpu_batch
from particula.dynamics.nucleation.nucleation_strategies import (
    ActivationNucleationStrategy,
    KineticNucleationStrategy,
)
from particula.dynamics.nucleation.particle_source import (
    get_nucleation_event_mass,
)
from particula.dynamics.nucleation.species_mapping import (
    get_nucleation_source_mass,
)
from particula.dynamics.nucleation.statistical_source import (
    DEFAULT_MAXIMUM_SLOT_WEIGHT,
    StatisticalSourceLayout,
    get_depleted_source_gas,
    get_source_inputs,
    get_source_ledger,
    validate_statistical_source,
)
from particula.gpu.kernels.nucleation import _plan_demand_work
from particula.particles._statistical.packet_ops import MIN_POSITIVE_COUNT
from particula.particles.statistical_archive import pack, unpack

_MIN_COUNT = wp.constant(wp.float64(MIN_POSITIVE_COUNT))
_SOURCE_BLOCK_DIM = 256


@no_type_check
@wp.func
def _source_slot_matches(
    stage: wp.int32,
    box: wp.int32,
    slot: wp.int32,
    count: wp.float64,
    mass: wp.array3d(dtype=wp.float64),
    charge: wp.array2d(dtype=wp.int64),
    member_mass: wp.array2d(dtype=wp.float64),
    source_charge: wp.array(dtype=wp.int64),
):
    """Select exact occupied points first, followed by vacant slots."""
    if stage != 0:
        return count == wp.float64(0.0)
    if count == wp.float64(0.0) or charge[box, slot] != source_charge[box]:
        return False
    for material in range(mass.shape[2]):
        if mass[box, slot, material] != member_mass[box, material]:
            return False
    return True


@no_type_check
@wp.kernel
def _admit_source(  # noqa: C901
    count: wp.array2d(dtype=wp.float64),
    mass: wp.array3d(dtype=wp.float64),
    charge: wp.array2d(dtype=wp.int64),
    point: wp.array2d(dtype=wp.bool),
    number: wp.array(dtype=wp.float64),
    factor: wp.array(dtype=wp.float64),
    member_mass: wp.array2d(dtype=wp.float64),
    source_charge: wp.array(dtype=wp.int64),
    limit: wp.float64,
    status: wp.array(dtype=wp.int32),
):
    """Deposit positive physical counts into matching points, then vacant rows.

    Each box writes an independent candidate ledger. A nonzero status discards
    all boxes before either particles or precursor inventory can be published.
    """
    box = wp.tid()
    demand = number[box] * factor[box]
    if not wp.isfinite(demand) or (
        number[box] > wp.float64(0.0) and demand <= wp.float64(0.0)
    ):
        status[box] = 2
        return
    rounding = wp.float64(0.0)
    for stage in range(2):
        for slot in range(count.shape[1]):
            if demand <= wp.float64(0.0):
                return
            old = count[box, slot]
            if not point[box, slot] or not _source_slot_matches(
                stage, box, slot, old, mass, charge, member_mass, source_charge
            ):
                continue
            added = wp.min(demand, limit - old)
            if added <= wp.float64(0.0):
                continue
            total = old + added
            if (
                total < _MIN_COUNT
                or wp.abs((total - old) - added) > wp.float64(1e-10) * added
                or demand - added == demand
            ):
                continue
            count[box, slot] = total
            charge[box, slot] = source_charge[box]
            for material in range(mass.shape[2]):
                mass[box, slot, material] = member_mass[box, material]
            # Carry the rounding error when splitting demand across slots.
            decrement = -added - rounding
            remaining = demand + decrement
            rounding = (remaining - demand) - decrement
            demand = remaining
    if demand > wp.float64(0.0):
        status[box] = 1


@no_type_check
@wp.kernel
def _admit_source_tiled(  # noqa: C901
    count: wp.array2d(dtype=wp.float64),
    mass: wp.array3d(dtype=wp.float64),
    charge: wp.array2d(dtype=wp.int64),
    point: wp.array2d(dtype=wp.bool),
    number: wp.array(dtype=wp.float64),
    factor: wp.array(dtype=wp.float64),
    member_mass: wp.array2d(dtype=wp.float64),
    source_charge: wp.array(dtype=wp.int64),
    limit: wp.float64,
    status: wp.array(dtype=wp.int32),
):
    """Block-cooperative parallel search for matching and vacant source rows."""
    box, tid = wp.tid()
    bdim = wp.block_dim()
    slots = count.shape[1]
    zero = wp.float64(0.0)
    demand = number[box] * factor[box]
    if not wp.isfinite(demand) or (number[box] > zero and demand <= zero):
        if tid == 0:
            status[box] = 2
        return
    rounding = zero
    for stage in range(2):
        scan_from = int(0)
        keep_going = int(1) if demand > zero else int(0)
        while keep_going != 0:
            cand = slots
            sl = scan_from + tid
            while sl < slots:
                old = count[box, sl]
                if point[box, sl] and _source_slot_matches(
                    stage,
                    box,
                    sl,
                    old,
                    mass,
                    charge,
                    member_mass,
                    source_charge,
                ):
                    added = wp.min(demand, limit - old)
                    if added > zero:
                        total = old + added
                        if (
                            total >= _MIN_COUNT
                            and wp.abs((total - old) - added)
                            <= wp.float64(1e-10) * added
                            and demand - added != demand
                        ):
                            if sl < cand:
                                cand = sl
                sl += bdim
            hit = wp.tile_min(wp.tile(cand))[0]
            if hit >= slots:
                keep_going = int(0)
            else:
                # Only lane zero reads and updates the winning slot. Publish
                # its deposit before any warp can start the next search.
                deposit = zero
                if tid == 0:
                    old = count[box, hit]
                    deposit = wp.min(demand, limit - old)
                    count[box, hit] = old + deposit
                    charge[box, hit] = source_charge[box]
                    for material in range(mass.shape[2]):
                        mass[box, hit, material] = member_mass[box, material]
                added = wp.tile_sum(wp.tile(deposit))[0]
                decrement = -added - rounding
                remaining = demand + decrement
                rounding = (remaining - demand) - decrement
                demand = remaining
                scan_from = hit + 1
                if demand <= zero:
                    keep_going = int(0)
    if tid == 0 and demand > zero:
        status[box] = 1


@no_type_check
@wp.kernel
def _plan_single_source_slot_tiled(  # noqa: C901
    count: wp.array2d(dtype=wp.float64),
    mass: wp.array3d(dtype=wp.float64),
    charge: wp.array2d(dtype=wp.int64),
    point: wp.array2d(dtype=wp.bool),
    number: wp.array(dtype=wp.float64),
    factor: wp.array(dtype=wp.float64),
    member_mass: wp.array2d(dtype=wp.float64),
    source_charge: wp.array(dtype=wp.int64),
    limit: wp.float64,
    plan_slot: wp.array(dtype=wp.int32),
    plan_total: wp.array(dtype=wp.float64),
    status: wp.array(dtype=wp.int32),
):
    """Read-only fast path planning single-slot deposit without buffer copies.

    status codes: 0=planned (plan_slot=-1 means zero demand), 1=exhausted,
    2=numeric range error, 3=needs multi-slot staged split.
    """
    box, tid = wp.tid()
    bdim = wp.block_dim()
    slots = count.shape[1]
    zero = wp.float64(0.0)
    demand = number[box] * factor[box]
    if not wp.isfinite(demand) or (number[box] > zero and demand <= zero):
        if tid == 0:
            status[box] = 2
        return
    if demand <= zero:
        if tid == 0:
            plan_slot[box] = -1
            plan_total[box] = zero
            status[box] = 0
        return

    cand0 = slots
    cand1 = slots
    sl = tid
    while sl < slots:
        if point[box, sl]:
            old = count[box, sl]
            if _source_slot_matches(
                0, box, sl, old, mass, charge, member_mass, source_charge
            ):
                added = wp.min(demand, limit - old)
                if added > zero:
                    total = old + added
                    if (
                        total >= _MIN_COUNT
                        and wp.abs((total - old) - added)
                        <= wp.float64(1e-10) * added
                        and demand - added != demand
                    ):
                        if sl < cand0:
                            cand0 = sl
            elif old == zero:
                added = wp.min(demand, limit)
                if added > zero and added >= _MIN_COUNT:
                    if sl < cand1:
                        cand1 = sl
        sl += bdim

    hit0 = wp.tile_min(wp.tile(cand0))[0]
    hit1 = wp.tile_min(wp.tile(cand1))[0]
    if tid == 0:
        hit = hit0 if hit0 < slots else hit1
        if hit >= slots:
            status[box] = 1
        else:
            old = count[box, hit]
            added = wp.min(demand, limit - old)
            if demand - added > zero:
                status[box] = 3
            else:
                plan_slot[box] = hit
                plan_total[box] = old + added
                status[box] = 0


@no_type_check
@wp.kernel
def _commit_single_source_slot(
    count: wp.array2d(dtype=wp.float64),
    mass: wp.array3d(dtype=wp.float64),
    charge: wp.array2d(dtype=wp.int64),
    member_mass: wp.array2d(dtype=wp.float64),
    source_charge: wp.array(dtype=wp.int64),
    plan_slot: wp.array(dtype=wp.int32),
    plan_total: wp.array(dtype=wp.float64),
):
    """Apply validated single-slot deposits in place across all boxes."""
    box = wp.tid()
    hit = plan_slot[box]
    if hit < 0:
        return
    count[box, hit] = plan_total[box]
    charge[box, hit] = source_charge[box]
    for material in range(mass.shape[2]):
        mass[box, hit, material] = member_mass[box, material]


class WarpStatisticalSource:
    """Hold original shape geometry and device-resident point-source rows."""

    def __init__(self, particles, *, device, algorithm_mode="optimized"):
        """Initialize a detached source table on the requested Warp device.

        Args:
            particles: Initial fitted or evolved statistical population.
            device: Concrete Warp device, for example "cuda:0".
            algorithm_mode: Implementation mode: ``"optimized"`` (default,
                reusing preallocated device staging and demand buffers) or
                ``"reference"`` (fresh per-call buffer allocations).
        """
        if not isinstance(algorithm_mode, str) or algorithm_mode not in (
            "optimized",
            "reference",
        ):
            raise ValueError(
                "algorithm_mode must be 'optimized' or 'reference'"
            )
        self.algorithm_mode = algorithm_mode
        self.device = str(wp.get_device(device))
        self._layout = StatisticalSourceLayout.from_particles(particles)
        self._count, self._mass, self._charge, self._point = (
            self._upload(values)
            for values in (
                self._layout.count,
                self._layout.mass,
                self._layout.charge,
                self._layout.point,
            )
        )
        self._volume = self._upload(self._layout.template.volume)
        self._unit_volume = self._upload(np.ones(particles.n_boxes))
        self._elapsed = 0.0
        self._opt_scratch = None

    def _upload(self, values):
        """Copy a numeric array to the explicitly selected device."""
        return wp.array(np.ascontiguousarray(values), device=self.device)

    def _get_opt_scratch(self, gas_shape=None):
        """Allocate or reuse device staging and demand scratch buffers."""
        cache = self._opt_scratch
        boxes = self._layout.template.n_boxes
        if cache is None:
            cache = {
                "count": wp.empty_like(self._count),
                "mass": wp.empty_like(self._mass),
                "charge": wp.empty_like(self._charge),
                "status": wp.zeros(boxes, dtype=wp.int32, device=self.device),
                "plan_slot": wp.empty(
                    boxes, dtype=wp.int32, device=self.device
                ),
                "plan_total": wp.empty(
                    boxes, dtype=wp.float64, device=self.device
                ),
                "member_mass": wp.empty(
                    (boxes, self._mass.shape[2]),
                    dtype=wp.float64,
                    device=self.device,
                ),
                "member_mass_key": None,
                "source_charge": wp.empty(
                    boxes, dtype=wp.int64, device=self.device
                ),
                "source_charge_key": None,
                "gas_molar_key": None,
                "molecules_key": None,
                "event_mass_key": None,
                "number_in": wp.empty(
                    boxes, dtype=wp.float64, device=self.device
                ),
                "demand_number": wp.empty(
                    boxes, dtype=wp.float64, device=self.device
                ),
                "demand_rate": wp.empty(
                    boxes, dtype=wp.float64, device=self.device
                ),
                "demand_potential": wp.empty(
                    boxes, dtype=wp.float64, device=self.device
                ),
                "demand_admitted": wp.empty(
                    boxes, dtype=wp.float64, device=self.device
                ),
                "demand_gate": wp.empty(
                    boxes, dtype=wp.int32, device=self.device
                ),
                "demand_invalid": wp.zeros(
                    2, dtype=wp.int32, device=self.device
                ),
                "demand_upstream": wp.zeros(
                    1, dtype=wp.int32, device=self.device
                ),
                "gas_shape": None,
                "gas_conc": None,
                "gas_molar": None,
                "env_sat": None,
                "molecules": None,
                "event_mass": None,
                "removal": None,
            }
            self._opt_scratch = cache
        if gas_shape is not None and cache["gas_shape"] != gas_shape:
            n_gas = gas_shape[1]
            cache["gas_shape"] = gas_shape
            cache["gas_conc"] = wp.empty(
                gas_shape, dtype=wp.float64, device=self.device
            )
            cache["gas_molar"] = wp.empty(
                n_gas, dtype=wp.float64, device=self.device
            )
            cache["env_sat"] = wp.empty(
                gas_shape, dtype=wp.float64, device=self.device
            )
            cache["molecules"] = wp.empty(
                n_gas, dtype=wp.int32, device=self.device
            )
            cache["event_mass"] = wp.empty(
                n_gas, dtype=wp.float64, device=self.device
            )
            cache["removal"] = wp.empty(
                gas_shape, dtype=wp.float64, device=self.device
            )
        return cache

    def _assign_if_changed(self, cache, key, arr, dtype):
        """Upload small host metadata only when its bytes actually change."""
        host = np.ascontiguousarray(arr, dtype=dtype)
        raw = host.tobytes()
        kname = f"{key}_key"
        if cache.get(kname) != raw:
            cache[key].assign(host)
            cache[kname] = raw

    def _stage(self, number, factor, member_mass, charge, limit):
        """Stage all device rows and reject the batch on exhaustion."""
        boxes = self._layout.template.n_boxes
        if self.algorithm_mode == "optimized":
            cache = self._get_opt_scratch()
            cache["status"].zero_()
            self._assign_if_changed(
                cache, "member_mass", member_mass, np.float64
            )
            self._assign_if_changed(cache, "source_charge", charge, np.int64)
            wp.launch_tiled(
                _plan_single_source_slot_tiled,
                dim=[boxes],
                inputs=[
                    self._count,
                    self._mass,
                    self._charge,
                    self._point,
                    number,
                    factor,
                    cache["member_mass"],
                    cache["source_charge"],
                    limit,
                    cache["plan_slot"],
                    cache["plan_total"],
                    cache["status"],
                ],
                block_dim=_SOURCE_BLOCK_DIM,
                device=self.device,
            )
            result = cache["status"].numpy()
            if np.all(result == 0):
                return ("single_slot", cache)
            if np.any(result == 3):
                wp.copy(cache["count"], self._count)
                wp.copy(cache["mass"], self._mass)
                wp.copy(cache["charge"], self._charge)
                cache["status"].zero_()
                staged = (cache["count"], cache["mass"], cache["charge"])
                wp.launch_tiled(
                    _admit_source_tiled,
                    dim=[boxes],
                    inputs=[
                        *staged,
                        self._point,
                        number,
                        factor,
                        cache["member_mass"],
                        cache["source_charge"],
                        limit,
                        cache["status"],
                    ],
                    block_dim=_SOURCE_BLOCK_DIM,
                    device=self.device,
                )
                result = cache["status"].numpy()
            else:
                staged = None
        else:
            staged = tuple(
                wp.clone(values)
                for values in (self._count, self._mass, self._charge)
            )
            status = wp.zeros(boxes, dtype=wp.int32, device=self.device)
            wp.launch(
                _admit_source,
                boxes,
                inputs=[
                    *staged,
                    self._point,
                    number,
                    factor,
                    self._upload(member_mass),
                    self._upload(charge),
                    limit,
                    status,
                ],
                device=self.device,
            )
            result = status.numpy()
        if np.any(result == 2):
            raise ValueError(
                "represented statistical birth count outside numeric range"
            )
        failed = np.flatnonzero(result)
        if len(failed):
            raise OverflowError(
                f"statistical source exhausted capacity in box {failed[0]}"
            )
        return staged

    def _commit_staged(self, staged):
        """Publish staged buffers atomically and recycle replaced arrays."""
        if (
            isinstance(staged, tuple)
            and len(staged) == 2
            and staged[0] == "single_slot"
        ):
            cache = staged[1]
            wp.launch(
                _commit_single_source_slot,
                self._layout.template.n_boxes,
                inputs=[
                    self._count,
                    self._mass,
                    self._charge,
                    cache["member_mass"],
                    cache["source_charge"],
                    cache["plan_slot"],
                    cache["plan_total"],
                ],
                device=self.device,
            )
            return
        if self.algorithm_mode == "optimized" and self._opt_scratch is not None:
            cache = self._opt_scratch
            cache["count"] = self._count
            cache["mass"] = self._mass
            cache["charge"] = self._charge
        self._count, self._mass, self._charge = staged

    def emit(
        self,
        number,
        member_mass,
        *,
        charge=0,
        maximum_slot_weight=DEFAULT_MAXIMUM_SLOT_WEIGHT,
    ):
        """Add external physical members without advancing time or debiting gas.

        Args:
            number: Physical counts, scalar or one per box.
            member_mass: Wet kg/member with water last, common or per box.
            charge: Integer elementary charge per member, scalar or per box.
            maximum_slot_weight: Maximum physical count per receiving point row.

        Returns:
            Per-box admitted number, dry kg, water kg and charge.
        """
        count, mass, charges = get_source_inputs(
            self._layout.template,
            number,
            member_mass,
            charge,
            maximum_slot_weight,
        )
        ledger = get_source_ledger(count, mass, charges)
        if self.algorithm_mode == "optimized":
            cache = self._get_opt_scratch()
            cache["number_in"].assign(
                np.ascontiguousarray(count, dtype=np.float64)
            )
            num_arg = cache["number_in"]
        else:
            num_arg = self._upload(count)
        staged = self._stage(
            num_arg,
            self._unit_volume,
            mass,
            charges,
            maximum_slot_weight,
        )
        self._commit_staged(staged)
        return ledger

    def _gas_demand(self, process, gas, environment, duration, per_event_mass):
        """Run the native activation or kinetic demand kernel on the device."""
        source = process.source_config
        strategy = source.strategy
        molecules = np.asarray(strategy.injection_composition.molecule_counts)
        if np.any(molecules > np.iinfo(np.int32).max):
            raise ValueError("device nucleation molecule count exceeds int32")
        boxes = gas.n_boxes
        saturation = strategy.validity_domain.saturation
        if self.algorithm_mode == "optimized":
            cache = self._get_opt_scratch(gas.concentration.shape)
            cache["gas_conc"].assign(
                np.ascontiguousarray(gas.concentration, dtype=np.float64)
            )
            self._assign_if_changed(
                cache, "gas_molar", gas.molar_mass, np.float64
            )
            cache["env_sat"].assign(
                np.ascontiguousarray(
                    environment.saturation_ratio, dtype=np.float64
                )
            )
            self._assign_if_changed(cache, "molecules", molecules, np.int32)
            self._assign_if_changed(
                cache, "event_mass", per_event_mass, np.float64
            )
            cache["demand_invalid"].zero_()
            cache["demand_upstream"].zero_()
            number = cache["demand_number"]
            rate = cache["demand_rate"]
            potential = cache["demand_potential"]
            admitted = cache["demand_admitted"]
            removal = cache["removal"]
            gate = cache["demand_gate"]
            invalid = cache["demand_invalid"]
            upstream = cache["demand_upstream"]
            gas_inputs = [
                cache["gas_conc"],
                cache["gas_molar"],
                cache["env_sat"],
                cache["molecules"],
                cache["event_mass"],
            ]
        else:
            number, rate, potential, admitted = [
                wp.empty(boxes, dtype=wp.float64, device=self.device)
                for _ in range(4)
            ]
            removal = wp.empty(
                gas.concentration.shape, dtype=wp.float64, device=self.device
            )
            gate = wp.empty(boxes, dtype=wp.int32, device=self.device)
            invalid = wp.zeros(2, dtype=wp.int32, device=self.device)
            upstream = wp.zeros(1, dtype=wp.int32, device=self.device)
            gas_inputs = [
                self._upload(gas.concentration),
                self._upload(gas.molar_mass),
                self._upload(environment.saturation_ratio),
                self._upload(molecules.astype(np.int32)),
                self._upload(per_event_mass),
            ]
        wp.launch(
            _plan_demand_work,
            boxes,
            inputs=[
                *gas_inputs,
                gas.n_species,
                source.precursor_index,
                int(saturation is not None),
                0.0 if saturation is None else saturation.lower,
                strategy.coefficient,
                strategy.survival_factor,
                duration,
                int(type(strategy) is KineticNucleationStrategy),
                number,
                rate,
                potential,
                admitted,
                removal,
                gate,
                invalid,
                upstream,
            ],
            device=self.device,
        )
        if np.any(invalid.numpy()):
            raise ValueError(
                "invalid device nucleation demand or precursor inventory"
            )
        return admitted, removal.numpy()

    def nucleate(self, process, gas, environment, time_step):
        """Commit one gas-limited formation interval using device source slots.

        Args:
            process: Native activation or kinetic Nucleation configuration.
            gas: Host inventory (kg/m³) debited for admitted material.
            environment: Host parcel temperatures, pressure and saturation.
            time_step: Nonnegative interval in seconds.

        Returns:
            Admitted number, dry kg, water kg and charge per box.
            Host gas and device particles publish after capacity checks.

        Raises:
            ValueError: A custom source strategy has no device translation.
            OverflowError: The admitted count exceeds available slot capacity.
        """
        duration = _cpu_batch.duration(time_step, 1)
        process_mode = getattr(process, "algorithm_mode", self.algorithm_mode)
        if not isinstance(process_mode, str) or process_mode not in (
            "optimized",
            "reference",
        ):
            raise ValueError(
                "algorithm_mode must be 'optimized' or 'reference'"
            )
        if process_mode != self.algorithm_mode:
            raise ValueError(
                "process.algorithm_mode must match carrier algorithm_mode"
            )
        particles = self._layout.template
        if type(process.source_config.strategy) not in (
            ActivationNucleationStrategy,
            KineticNucleationStrategy,
        ):
            raise ValueError(
                "Warp nucleation requires a built-in activation or kinetic law"
            )
        validate_statistical_source(
            process, particles, gas, environment, domain_only=True
        )
        updated = self._elapsed + duration
        if duration and (
            not np.isfinite(updated)
            or updated <= self._elapsed
            or any(
                not np.isfinite(box.clock + updated)
                or box.clock + updated <= box.clock + self._elapsed
                for box in particles.boxes
            )
        ):
            raise ValueError("statistical source clock cannot advance")
        composition = process.source_config.strategy.injection_composition
        per_event = get_nucleation_event_mass(
            composition.molecule_counts, gas.molar_mass
        )
        dry = get_nucleation_source_mass(
            particles.n_species,
            gas,
            process.source_config.species_map,
            per_event,
        )
        admitted, removal = self._gas_demand(
            process, gas, environment, duration, per_event
        )
        number = admitted.numpy() * particles.volume
        limit = process.commit_config.maximum_slot_weight
        counts, mass, charges = get_source_inputs(
            particles,
            number,
            np.r_[dry, 0.0],
            process.commit_config.source_charge,
            limit,
        )
        ledger = get_source_ledger(counts, mass, charges)
        remaining = get_depleted_source_gas(gas, removal)
        staged = self._stage(admitted, self._volume, mass, charges, limit)
        gas.concentration[:] = remaining
        self._commit_staged(staged)
        self._elapsed = updated
        return ledger

    def to_cpu(self):
        """Download source slots and restore an independent population."""
        return self._layout.restore(
            self._count.numpy(),
            self._mass.numpy(),
            self._charge.numpy(),
            self._elapsed,
        )

    def checkpoint_state(self):
        """Export exact mutable slots, original geometry and elapsed seconds."""
        header, arrays = pack(self._layout.template)
        state = {
            "header": np.frombuffer(
                json.dumps(header).encode(), dtype=np.uint8
            ).copy(),
            "elapsed": np.array(self._elapsed),
            "count": self._count.numpy().copy(),
            "mass": self._mass.numpy().copy(),
            "charge": self._charge.numpy().copy(),
        }
        state.update(
            {"template." + key: val.copy() for key, val in arrays.items()}
        )
        if self.algorithm_mode == "reference":
            state["algorithm_mode"] = np.asarray(1, dtype=np.int64)
        return state

    @staticmethod
    def _read_state(state):
        """Validate slot provenance and vacancy before device upload."""
        keys = {name for name in state if not name.startswith("template.")}
        optional = {"algorithm_mode"} if "algorithm_mode" in keys else set()
        if (
            keys != {"header", "elapsed", "count", "mass", "charge"} | optional
            or state["header"].dtype != np.uint8
            or state["header"].ndim != 1
        ):
            raise ValueError("invalid statistical source checkpoint schema")
        algorithm_mode = "optimized"
        if "algorithm_mode" in state:
            mode_arr = state["algorithm_mode"]
            if (
                mode_arr.shape != ()
                or mode_arr.dtype != np.int64
                or int(mode_arr.item()) != 1
            ):
                raise ValueError(
                    "invalid statistical source checkpoint algorithm_mode"
                )
            algorithm_mode = "reference"
        header = json.loads(state["header"].tobytes().decode())
        template = unpack(
            header,
            {
                name[9:]: value
                for name, value in state.items()
                if name.startswith("template.")
            },
        )
        layout = StatisticalSourceLayout.from_particles(template)
        if (
            state["elapsed"].shape != ()
            or state["elapsed"].dtype != np.float64
            or not np.isfinite(state["elapsed"])
            or state["elapsed"] < 0
        ):
            raise ValueError("invalid statistical source checkpoint clock")
        for name in ("count", "mass", "charge"):
            array, original = state[name], getattr(layout, name)
            if (
                array.shape != original.shape
                or array.dtype != original.dtype
                or not np.isfinite(array).all()
            ):
                raise ValueError("invalid statistical source checkpoint arrays")
        count, mass, charge = (
            state[key] for key in ("count", "mass", "charge")
        )
        original = layout.count > 0
        if (
            np.any(count < layout.count)
            or np.any(count[~layout.point] != layout.count[~layout.point])
            or not np.array_equal(mass[original], layout.mass[original])
            or not np.array_equal(charge[original], layout.charge[original])
            or np.any(mass < 0)
            or np.any(mass[count == 0] != 0)
            or np.any(charge[count == 0] != 0)
            or np.any((count > 0) & layout.point & ~(mass > 0).any(axis=2))
            or np.any(np.diff((count > 0).astype(int), axis=1) > 0)
        ):
            raise ValueError("inconsistent statistical source checkpoint slots")
        layout.restore(count, mass, charge, float(state["elapsed"]))
        return template, algorithm_mode

    @classmethod
    def validate_checkpoint_state(cls, state):
        """Return physical box count after validating every checkpoint field.

        Args:
            state: Detached numeric arrays returned by checkpoint_state.
        """
        template, _ = cls._read_state(state)
        return template.n_boxes

    @classmethod
    def from_checkpoint_state(cls, state, *, device):
        """Restore a validated fixed-capacity source ledger on a Warp device.

        Args:
            state: Mapping of source geometry, physical point slots and clock.
            device: Explicit Warp device.

        Returns:
            A direct source carrier that continues the saved slot order.
        """
        template, algorithm_mode = cls._read_state(state)
        result = cls(template, device=device, algorithm_mode=algorithm_mode)
        result._count, result._mass, result._charge = (
            result._upload(state[name]) for name in ("count", "mass", "charge")
        )
        result._elapsed = float(state["elapsed"])
        return result
