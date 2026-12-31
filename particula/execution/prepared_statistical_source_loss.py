"""Prepared fixed-capacity statistical particle sources and sinks."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import warp as wp

from particula import _cpu_batch
from particula.aerosol_validation import validate_aerosol_structure
from particula.box_process import validate_time
from particula.dynamics import Dilution, Nucleation, WallLoss
from particula.dynamics.nucleation.statistical_source import (
    DEFAULT_MAXIMUM_SLOT_WEIGHT,
    validate_statistical_source,
)
from particula.execution import Backend
from particula.execution._statistical_session import (
    StatisticalSession,
    _stream_words,
    _validate_forcing,
)
from particula.execution.gpu_restart import _device_identity, _runtime
from particula.execution.prepared_nucleation import source_plan
from particula.execution.prepared_processes import _plan_dilution, _ProcessPlan
from particula.execution.prepared_types import StatisticalSourceLossCheckpoint
from particula.execution.prepared_updates import forcing_array


def _source_loss_plan(process, gas, n_boxes):
    """Bind source chemistry, geometry or dilution rate and survival policy."""
    algorithm_mode = getattr(process, "algorithm_mode", "optimized")
    if not isinstance(algorithm_mode, str) or algorithm_mode not in (
        "optimized",
        "reference",
    ):
        raise ValueError("algorithm_mode must be 'optimized' or 'reference'")
    if type(process) is Nucleation:
        from particula.execution.prepared_updates import (
            validate_extension_freshness,
        )

        plan = source_plan(process, gas.name, n_boxes)
        validate_extension_freshness((plan,))
        commit = process.commit_config
        extra = (
            ("maximum_slot_weight", float(commit.maximum_slot_weight)),
            ("source_charge", float(commit.source_charge)),
        )
    else:
        from particula.dynamics.statistical_loss import validate_process

        if type(process) not in (Dilution, WallLoss):
            raise ValueError(
                "restart requires native nucleation, wall loss or dilution"
            )
        validate_process(process)
        if type(process) is Dilution:
            plan = _plan_dilution(process, None)
        else:
            from particula.execution.prepared_processes import _wall_loss_plan

            plan = _wall_loss_plan(process.wall_loss_strategy, statistical=True)
        extra = (("statistical_survival", process.statistical_survival),)
    if algorithm_mode != "optimized":
        extra += (("algorithm_mode", algorithm_mode),)
    return _ProcessPlan(plan.family, plan.parameters + extra)


def _carrier_class(family):
    """Resolve the native Warp carrier for a validated process signature."""
    if family == "nucleation":
        from particula.gpu.statistical_source import WarpStatisticalSource

        return WarpStatisticalSource
    if family in ("dilution", "wall_loss"):
        from particula.gpu.statistical_loss import WarpStatisticalLoss

        return WarpStatisticalLoss
    raise ValueError("unknown statistical source or loss family")


class PreparedStatisticalSourceLoss(StatisticalSession):
    """Own one statistical source or sink and its fixed-step simulation clock.

    Use Nucleation.prepare(), WallLoss.prepare() or Dilution.prepare().
    Source pulses are instantaneous. The most recent operation's extensive
    ledger is available through process_diagnostics(). Use checkpoint() to
    preserve forcing, slot order and stochastic continuation.
    """

    def __init__(
        self,
        carrier,
        plan,
        process,
        gas,
        environment,
        time_step,
        initial_time,
        completed_steps,
    ):
        """Bind detached forcing and process settings to a resident carrier."""
        super().__init__(
            carrier, gas, environment, time_step, initial_time, completed_steps
        )
        self._plan = plan
        self._process = deepcopy(process)
        self._last_ledger = None
        self._device_gas = (
            None
            if plan.family == "nucleation"
            else wp.array(
                self._gas.concentration,
                dtype=wp.float64,
                device=self.device.native,
            )
        )
        self._device_temperature = (
            None
            if plan.family == "nucleation"
            else wp.array(
                self._environment.temperature,
                dtype=wp.float64,
                device=self.device.native,
            )
        )
        self._device_pressure = (
            None
            if plan.family == "nucleation"
            else wp.array(
                self._environment.pressure,
                dtype=wp.float64,
                device=self.device.native,
            )
        )

    @classmethod
    def prepare(
        cls,
        process,
        aerosol,
        device,
        time_step,
        initial_time,
        root_seed,
        logical_box_ids,
    ):
        """Validate and upload a fitted population for a fixed-step process.

        Args:
            process: Native nucleation, chamber wall loss or dilution law.
            aerosol: Fitted particles with full gas and physical environment.
            device: Selected Particula Warp device.
            time_step: Outer physical interval [s].
            initial_time: Absolute simulation clock at admission [s].
            root_seed: Fresh unsigned seed for stochastic member survival.
            logical_box_ids: Unique logical stream IDs in physical box order.

        Returns:
            A detached owner ready to take its first complete step.
        """
        particles = aerosol.particles
        validate_aerosol_structure(particles, aerosol.gas, aerosol.environment)
        particles.validate_representation()
        _validate_forcing(aerosol.gas, aerosol.environment, particles.n_boxes)
        if aerosol.fields.specs:
            raise ValueError(
                "statistical sources and losses require a field transport law"
            )
        if type(process) is Nucleation:
            validate_statistical_source(
                process,
                particles,
                aerosol.gas,
                aerosol.environment,
                domain_only=True,
            )
        plan = _source_loss_plan(process, aerosol.gas, particles.n_boxes)
        # Validate logical IDs even for deterministic processes. Only a
        # stochastic sink initializes a fresh stream in the resident state.
        words = _stream_words(
            particles, root_seed, logical_box_ids, "wall_loss"
        )
        kwargs = {
            "algorithm_mode": plan.values.get("algorithm_mode", "optimized")
        }
        if plan.values.get("statistical_survival") == "binomial":
            if plan.family == "dilution":
                # Domain separation from the wall-loss namespace.
                words ^= np.uint64(0xD14D710B)
            particles = particles.copy()
            for box, word in zip(particles.boxes, words, strict=True):
                box.rng[:] = (word, 0)
            kwargs["stream_keys"] = words
        carrier = _carrier_class(plan.family)(
            particles, device=device.native, **kwargs
        )
        return cls(
            carrier,
            plan,
            process,
            aerosol.gas,
            aerosol.environment,
            time_step,
            initial_time,
            0,
        )

    def step(self):
        """Advance all boxes and record the accepted source or sink ledger."""
        with self._lock:
            self._require_active()
            validate_time(
                self._initial_time + (self.completed_steps + 1) * self.time_step
            )
            if self._plan.family == "nucleation":
                ledger = self._carrier.nucleate(
                    self._process, self._gas, self._environment, self.time_step
                )
            else:
                ledger = self._carrier.step(
                    self._process,
                    self._device_temperature,
                    self._device_pressure,
                    self.time_step,
                    gas_concentration=self._device_gas,
                )
            self._last_ledger = ledger
            self._completed_steps += 1

    def process_diagnostics(self):
        """Return this session's last detached source or sink ledger.

        A freshly prepared or resumed owner returns None until a step or
        external emission commits. A rejected operation retains the previous
        observation. Physical inventories and the random continuation belong
        to the checkpoint.
        """
        with self._lock:
            self._require_active()
            return deepcopy(self._last_ledger)

    def emit(
        self,
        number,
        member_mass,
        *,
        charge=0,
        maximum_slot_weight=DEFAULT_MAXIMUM_SLOT_WEIGHT,
    ):
        """Add an external pulse on a source owner without advancing the clock.

        Args:
            number: Physical number added per box, including fractional counts.
            member_mass: Species masses per member [kg], water last.
            charge: Elementary charges per emitted member.
            maximum_slot_weight: Maximum physical members per new slot.

        Returns:
            Detached external-source ledger in absolute per-box units.
        """
        with self._lock:
            self._require_active()
            if self._plan.family != "nucleation":
                raise ValueError(
                    "emission requires a prepared statistical source"
                )
            ledger = self._carrier.emit(
                number,
                member_mass,
                charge=charge,
                maximum_slot_weight=maximum_slot_weight,
            )
            self._last_ledger = ledger
            return deepcopy(ledger)

    def _snapshot_gas(self):
        """Download current full-gas concentrations at observation time."""
        gas = self._gas.copy()
        if self._device_gas is not None:
            gas.concentration[:] = self._device_gas.numpy()
        return gas

    def update_gas(self, concentration):
        """Replace full-gas concentrations [kg/m³] at a committed boundary."""
        with self._lock:
            self._require_active()
            values = forcing_array(
                concentration,
                self._gas.concentration.shape,
                "concentration",
                positive=False,
            )
            if self._device_gas is not None:
                self._device_gas.assign(values)
            self._gas.concentration[:] = values

    def update_environment(
        self, *, temperature=None, pressure=None, saturation_ratio=None
    ):
        """Set temperature [K], pressure [Pa] or saturation ratio [1]."""
        with self._lock:
            super().update_environment(
                temperature=temperature,
                pressure=pressure,
                saturation_ratio=saturation_ratio,
            )
            if self._device_temperature is not None and temperature is not None:
                self._device_temperature.assign(self._environment.temperature)
            if self._device_pressure is not None and pressure is not None:
                self._device_pressure.assign(self._environment.pressure)

    def close(self):
        """Release particle and gas arrays without forcing a host download."""
        with self._lock:
            super().close()
            self._device_gas = None
            self._device_temperature = None
            self._device_pressure = None

    def checkpoint(self):
        """Save detached state, including committed external pulses."""
        with self._lock:
            self._require_active()
            state = self._carrier.checkpoint_state()
            return StatisticalSourceLossCheckpoint(
                1,
                _runtime(),
                _device_identity(wp.get_device(self.device.native)),
                self._plan,
                tuple((key, state[key].copy()) for key in sorted(state)),
                self._snapshot_gas(),
                self._environment.copy(),
                self._initial_time,
                self.time_step,
                self.completed_steps,
            )


def validate_source_loss_checkpoint(saved):
    """Validate the carrier arrays, process signature and elapsed clocks.

    Args:
        saved: Detached fixed-step statistical source or loss checkpoint.

    Returns:
        Host continuation arrays, validated before device allocation.
    """
    if (
        type(saved) is not StatisticalSourceLossCheckpoint
        or type(saved.schema_version) is not int
        or saved.schema_version != 1
        or saved.runtime != _runtime()
        or type(saved.device) is not tuple
        or len(saved.device) != 5
        or type(saved.device[0]) is not str
        or type(saved.process) is not _ProcessPlan
    ):
        raise ValueError("incompatible statistical source or loss restart")
    if type(saved.completed_steps) is not int or saved.completed_steps < 0:
        raise ValueError("invalid statistical restart step count")
    dt = _cpu_batch.duration(saved.time_step, 1)
    elapsed = saved.completed_steps * dt
    validate_time(validate_time(saved.initial_time) + elapsed)
    state = dict(saved.state)
    if len(state) != len(saved.state):
        raise ValueError("duplicate statistical checkpoint array name")
    n_boxes = _carrier_class(saved.process.family).validate_checkpoint_state(
        state
    )
    state_mode = "reference" if "algorithm_mode" in state else "optimized"
    if state_mode != saved.process.values.get("algorithm_mode", "optimized"):
        raise ValueError(
            "inconsistent statistical algorithm_mode in checkpoint"
        )
    _validate_forcing(saved.gas, saved.environment, n_boxes)
    tolerance = min(1e-7, (saved.completed_steps + 1) * np.finfo(float).eps)
    if not np.isclose(state["elapsed"].item(), elapsed, rtol=tolerance, atol=0):
        raise ValueError("statistical ledger and outer clock disagree")
    return state


def resume_source_loss(processes, saved, backend, device, registry, subcycling):
    """Restore a source or sink on its original device and process law."""
    state = validate_source_loss_checkpoint(saved)
    if (
        backend is not Backend.WARP
        or len(processes) != 1
        or registry is not None
        or subcycling is not None
        or _source_loss_plan(processes[0], saved.gas, saved.gas.n_boxes)
        != saved.process
    ):
        raise ValueError(
            "restart requires the original source or loss configuration"
        )
    target = wp.get_device(saved.device[0] if device is None else device)
    if _device_identity(target) != saved.device:
        raise ValueError(
            "statistical restart requires the exact checkpoint device"
        )
    carrier = _carrier_class(saved.process.family).from_checkpoint_state(
        state, device=target.alias
    )
    return PreparedStatisticalSourceLoss(
        carrier,
        saved.process,
        processes[0],
        saved.gas,
        saved.environment,
        saved.time_step,
        saved.initial_time,
        saved.completed_steps,
    )
