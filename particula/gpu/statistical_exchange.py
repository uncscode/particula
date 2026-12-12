"""Fixed-allocation transport of statistical shapes between closed boxes."""

# mypy: disable-error-code="valid-type"

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace

import numpy as np
import warp as wp

from particula._cpu_batch import duration
from particula.dynamics.ions.statistical import StatisticalIonInventory
from particula.gpu.conversion import _validate_device
from particula.particles.statistical_exchange import (
    StatisticalExchange,
    mix_statistical_particles,
)
from particula.particles.statistical_particle_data import (
    StatisticalParticleData,
)


@wp.kernel
def _mix_sources(
    offsets: wp.array(dtype=wp.int32),
    donors: wp.array(dtype=wp.int32),
    coefficients: wp.array(dtype=wp.float64),
    source: wp.array2d(dtype=wp.float64),
    target: wp.array2d(dtype=wp.float64),
):
    """Read one frozen generation, including any trailing ion columns."""
    receiver, column = wp.tid()  # type: ignore[misc]
    amount = wp.float64(0.0)
    for index in range(offsets[receiver], offsets[receiver + 1]):
        amount += coefficients[index] * source[donors[index], column]
    target[receiver, column] = amount


@dataclass(frozen=True)
class StatisticalExchangeCheckpoint:
    """Detached source catalog and current coefficients for exact replay."""

    particles: StatisticalParticleData
    ions: StatisticalIonInventory | None
    exchange: StatisticalExchange
    time_step: float
    device: str
    weights: np.ndarray


class WarpStatisticalExchange:
    """Transport an immutable source catalog through repeated explicit steps.

    One column per original parcel holds its fractional contribution to
    every receiver. An additional three columns hold optional ion counts.
    This costs O(boxes²) weights independent of the number of exchanges.
    Geometry is read only at the snapshot boundary. Rebind after any change
    to the physical shapes. Enqueue and observe on the same device stream.
    """

    def __init__(self, particles, exchange, *, time_step, device, ions=None):
        """Freeze a closed network and allocate both generations once.

        Args:
            particles: Native statistical population with unique box IDs.
            exchange: Constant directed fractional transfer rates.
            time_step: Time interval per transfer in seconds.
            device: Explicit Warp CPU or CUDA device.
            ions: Optional bound free positive, negative and neutral counts.
        """
        particles.validate_representation()
        if type(exchange) is not StatisticalExchange:
            raise TypeError("expected StatisticalExchange")
        self._device = _validate_device(wp, device)
        self._step = duration(time_step, 1)
        self._exchange = exchange
        self._particles = particles.copy()
        self._ions = deepcopy(ions)
        size = particles.n_boxes
        transfer = exchange.matrix(particles.box_ids, self._step)
        initial = np.eye(size)
        if ions is not None:
            ions.validate(particles)
            initial = np.column_stack((initial, ions.counts))
        receiver, donor = np.nonzero(transfer)
        offsets = np.concatenate(
            ([0], np.cumsum(np.bincount(receiver, minlength=size)))
        )
        self._weights = wp.array(initial, dtype=wp.float64, device=device)
        self._next = wp.empty_like(self._weights)
        self._inputs = [
            wp.array(offsets, dtype=wp.int32, device=device),
            wp.array(donor, dtype=wp.int32, device=device),
            wp.array(
                transfer[receiver, donor], dtype=wp.float64, device=device
            ),
            self._weights,
            self._next,
        ]

    @classmethod
    def from_communication(
        cls, particles, configuration, *, time_step, device, ions=None
    ):
        """Freeze a native particle-only graph at the setup boundary.

        Args:
            particles: Initial population in the map's positional box order.
            configuration: CommunicationConfiguration with fixed volumes.
                Map arrays are validated and read once. Later changes to the
                caller's arrays require preparing a new exchange.
            time_step: Fixed transfer interval in seconds.
            device: Warp CPU or CUDA target holding the supplied map.
            ions: Optional free-ion and neutral counts in the same box order.

        Returns:
            An independent exchange owner with fixed graph addresses.
        """
        from particula.execution.resident_communication import (
            get_statistical_exchange,
        )

        return cls(
            particles,
            get_statistical_exchange(particles, configuration, device=device),
            time_step=time_step,
            device=device,
            ions=ions,
        )

    def step(self):
        """Enqueue one transfer with stable graph addresses."""
        wp.launch(
            _mix_sources,
            dim=self._weights.shape,
            inputs=self._inputs,
            device=self._device,
        )
        wp.copy(self._weights, self._next)

    def _read(self):
        """Observe pending work and validate physical inventories."""
        values = self._weights.numpy().copy()
        size = self._particles.n_boxes
        ions = self._ions
        if ions is not None:
            ions = replace(ions, counts=values[:, size:].copy())
            ions.validate(self._particles)
        return values[:, :size].copy(), ions

    def snapshot(self):
        """Return detached native particles and pools at the transfer boundary.

        Particle clocks belong to the driving physics cycle. Transfers alone
        preserve those clocks and the local random streams.
        """
        weights, ions = self._read()
        return mix_statistical_particles(self._particles, weights), ions

    def checkpoint(self):
        """Download coefficients without remapping or refitting a source."""
        weights, ions = self._read()
        return StatisticalExchangeCheckpoint(
            self._particles.copy(),
            ions,
            self._exchange,
            self._step,
            self._device.alias,
            weights,
        )

    @classmethod
    def resume(cls, saved):
        """Restore new arrays on the original device for fresh capture."""
        if type(saved) is not StatisticalExchangeCheckpoint:
            raise TypeError("expected a statistical exchange checkpoint")
        weights = saved.weights
        size = saved.particles.n_boxes
        if (
            type(weights) is not np.ndarray
            or weights.dtype != np.float64
            or weights.shape != (size, size)
            or not np.isfinite(weights).all()
            or np.any(weights < 0)
            or not np.allclose(weights.sum(0), 1, rtol=1e-12, atol=0)
        ):
            raise ValueError("invalid exchange checkpoint weights")
        owner = cls(
            saved.particles,
            saved.exchange,
            time_step=saved.time_step,
            device=saved.device,
            ions=saved.ions,
        )
        if saved.ions is not None:
            weights = np.column_stack((weights, saved.ions.counts))
        owner._weights.assign(weights)
        return owner
