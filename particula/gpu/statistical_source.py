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


class WarpStatisticalSource:
    """Hold original shape geometry and device-resident point-source rows."""

    def __init__(self, particles, *, device):
        """Initialize a detached source table on the requested Warp device.

        Args:
            particles: Initial fitted or evolved statistical population.
            device: Concrete Warp device, for example "cuda:0".
        """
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

    def _upload(self, values):
        """Copy a numeric array to the explicitly selected device."""
        return wp.array(np.ascontiguousarray(values), device=self.device)

    def _stage(self, number, factor, member_mass, charge, limit):
        """Stage all device rows and reject the batch on exhaustion."""
        staged = tuple(
            wp.clone(values)
            for values in (self._count, self._mass, self._charge)
        )
        boxes = self._layout.template.n_boxes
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
        self._count, self._mass, self._charge = self._stage(
            self._upload(count),
            self._unit_volume,
            mass,
            charges,
            maximum_slot_weight,
        )
        return ledger

    def _gas_demand(self, process, gas, environment, duration, per_event_mass):
        """Run the native activation or kinetic demand kernel on the device."""
        source = process.source_config
        strategy = source.strategy
        molecules = np.asarray(strategy.injection_composition.molecule_counts)
        if np.any(molecules > np.iinfo(np.int32).max):
            raise ValueError("device nucleation molecule count exceeds int32")
        boxes = gas.n_boxes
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
        saturation = strategy.validity_domain.saturation
        wp.launch(
            _plan_demand_work,
            boxes,
            inputs=[
                self._upload(gas.concentration),
                self._upload(gas.molar_mass),
                self._upload(environment.saturation_ratio),
                self._upload(molecules.astype(np.int32)),
                self._upload(per_event_mass),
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
        self._count, self._mass, self._charge = staged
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
        return state

    @staticmethod
    def _read_state(state):
        """Validate slot provenance and vacancy before device upload."""
        keys = {name for name in state if not name.startswith("template.")}
        if (
            keys != {"header", "elapsed", "count", "mass", "charge"}
            or state["header"].dtype != np.uint8
            or state["header"].ndim != 1
        ):
            raise ValueError("invalid statistical source checkpoint schema")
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
        return template

    @classmethod
    def validate_checkpoint_state(cls, state):
        """Return physical box count after validating every checkpoint field.

        Args:
            state: Detached numeric arrays returned by checkpoint_state.
        """
        return cls._read_state(state).n_boxes

    @classmethod
    def from_checkpoint_state(cls, state, *, device):
        """Restore a validated fixed-capacity source ledger on a Warp device.

        Args:
            state: Mapping of source geometry, physical point slots and clock.
            device: Explicit Warp device.

        Returns:
            A direct source carrier that continues the saved slot order.
        """
        result = cls(cls._read_state(state), device=device)
        result._count, result._mass, result._charge = (
            result._upload(state[name]) for name in ("count", "mass", "charge")
        )
        result._elapsed = float(state["elapsed"])
        return result
