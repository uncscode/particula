"""Shared clock, forcing and observation for fitted GPU populations."""

from numbers import Integral
from threading import RLock
from typing import Any

import numpy as np
import warp as wp

from particula.aerosol import Aerosol
from particula.execution import Backend, Device
from particula.execution.prepared_updates import forcing_array
from particula.execution.rng import (
    MAX_ROOT_SEED,
    StreamKey,
    _derive_initial_word,
)
from particula.gas import EnvironmentData, GasData


def _validate_forcing(gas, environment, n_boxes):
    """Check forcing shapes, dtypes and physical bounds before upload."""
    if type(gas) is not GasData or type(environment) is not EnvironmentData:
        raise TypeError("expected native GasData and EnvironmentData")
    if (
        gas.n_boxes != n_boxes
        or environment.n_boxes != n_boxes
        or environment.saturation_ratio.shape != (n_boxes, gas.n_species)
        or gas.concentration.shape != (n_boxes, gas.n_species)
        or gas.molar_mass.shape != (gas.n_species,)
        or gas.partitioning.shape != (gas.n_species,)
        or gas.partitioning.dtype != np.bool_
        or not gas.name
        or not all(type(name) is str and name.strip() for name in gas.name)
        or len(set(gas.name)) != len(gas.name)
    ):
        raise ValueError("inconsistent gas or environment schema")
    for values in (
        gas.concentration,
        gas.molar_mass,
        environment.temperature,
        environment.pressure,
        environment.saturation_ratio,
    ):
        if values.dtype != np.float64 or not np.all(np.isfinite(values)):
            raise ValueError("forcing requires finite float64 arrays")
    if np.any(gas.molar_mass <= 0) or np.any(gas.concentration < 0):
        raise ValueError(
            "gas molar mass must be positive and concentration nonnegative"
        )
    environment.__post_init__()


def _stream_words(particles, root_seed, box_ids, namespace):
    """Validate the seed and derive independent words in logical box order."""
    if (
        isinstance(root_seed, bool)
        or not isinstance(root_seed, Integral)
        or not 0 <= root_seed <= MAX_ROOT_SEED
    ):
        raise ValueError("root_seed must be an unsigned 32-bit integer")
    if box_ids is None:
        box_ids = tuple(str(identifier) for identifier in particles.box_ids)
    if type(box_ids) is not tuple or len(box_ids) != particles.n_boxes:
        raise ValueError("logical_box_ids must have one entry per box")
    words = [
        _derive_initial_word(root_seed, StreamKey(1, namespace, identifier))
        for identifier in box_ids
    ]
    if len(set(words)) != len(words):
        raise ValueError("logical box streams must be distinct")
    return np.asarray(words, dtype=np.uint64)


class StatisticalSession:
    """Common lifetime and forcing operations for an owned Warp carrier."""

    def __init__(
        self,
        carrier,
        gas,
        environment,
        time_step,
        initial_time,
        completed_steps,
    ):
        """Bind a resident carrier to detached forcing and a physical clock."""
        self._lock = RLock()
        self._carrier: Any = carrier
        self._device = Device(Backend.WARP, wp.get_device(carrier.device).alias)
        self._gas, self._environment = gas.copy(), environment.copy()
        self._time_step, self._initial_time = time_step, initial_time
        self._completed_steps = completed_steps

    def step(self):
        """Advance one process-specific outer interval."""
        raise NotImplementedError

    @property
    def device(self):
        """Return the explicit Warp target."""
        return self._device

    @property
    def time_step(self):
        """Return the duration of a complete step [s]."""
        return self._time_step

    @property
    def completed_steps(self):
        """Return the number of committed outer steps."""
        return self._completed_steps

    @property
    def simulated_time(self):
        """Return the elapsed time covered by committed steps [s]."""
        return self._completed_steps * self._time_step

    @property
    def current_time(self):
        """Return absolute time at the last committed step [s]."""
        return self._initial_time + self.simulated_time

    @property
    def closed(self):
        """Return whether the device sampler has been released."""
        return self._carrier is None

    @property
    def gas_names(self):
        """Return gas species names in concentration-array order."""
        return tuple(self._gas.name)

    def _require_active(self):
        """Reject access after the resident sampler has been released."""
        if self.closed:
            raise RuntimeError("prepared statistical session is closed")

    def run(self, steps):
        """Advance a nonnegative integer number of complete steps."""
        if (
            isinstance(steps, bool)
            or not isinstance(steps, Integral)
            or steps < 0
        ):
            raise ValueError("steps must be a nonnegative integer")
        with self._lock:
            self._require_active()
            for _ in range(steps):
                self.step()

    def synchronize(self):
        """Wait for the selected Warp device at an observation boundary."""
        with self._lock:
            self._require_active()
            wp.synchronize_device(self.device.native)

    def snapshot(self):
        """Download a detached population, gas and environment."""
        with self._lock:
            self._require_active()
            return Aerosol(
                particles=self._carrier.to_cpu(),
                gas=self._snapshot_gas(),
                environment=self._environment.copy(),
            )

    def update_environment(
        self, *, temperature=None, pressure=None, saturation_ratio=None
    ):
        """Set temperature [K], pressure [Pa] or saturation ratio [1]."""
        with self._lock:
            self._require_active()
            candidate = self._environment.copy()
            if all(
                value is None
                for value in (temperature, pressure, saturation_ratio)
            ):
                raise ValueError("supply at least one environment field")
            for name, value in (
                ("temperature", temperature),
                ("pressure", pressure),
                ("saturation_ratio", saturation_ratio),
            ):
                if value is not None:
                    array = getattr(candidate, name)
                    array[:] = forcing_array(
                        value,
                        array.shape,
                        name,
                        positive=name != "saturation_ratio",
                    )
            self._environment = candidate

    def update_gas(self, concentration):
        """Set detached full-gas concentrations [kg/m³] in gas_names order."""
        with self._lock:
            self._require_active()
            array = self._gas.concentration
            array[:] = forcing_array(
                concentration, array.shape, "concentration", positive=False
            )

    def _snapshot_gas(self):
        """Return detached gas forcing in full species order."""
        return self._gas.copy()

    def close(self):
        """Release the owned device arrays without downloading a snapshot."""
        with self._lock:
            self._carrier = None

    def __enter__(self):
        """Return the open owner for a bounded simulation scope."""
        self._require_active()
        return self

    def __exit__(self, *_exc):
        """Release the resident sampler at scope exit."""
        self.close()
