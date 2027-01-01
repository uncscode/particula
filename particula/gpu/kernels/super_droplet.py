"""Resident weighted super-droplets with tabulated or native pair rates.

This standalone reference solver follows Shima et al. (2009), §5.1.3,
https://doi.org/10.1002/qj.441. It does not use the equal-weight resolved
pipeline or the private dry Brownian lattice.
"""

import sys
from dataclasses import dataclass
from hashlib import sha256
from numbers import Real

import numpy as np
import warp as wp
from numpy.typing import NDArray

from particula.gpu.dynamics.van_der_waals import prepare_capture
from particula.gpu.kernels._coagulation_config import (
    VAN_DER_WAALS_MECHANISM_FLAG,
    CoagulationMechanismConfig,
    resolve_coagulation_mechanism_config,
    validate_coagulation_mechanism_capabilities,
)
from particula.gpu.kernels._super_droplet_reference import (
    Buffers,
    commit,
    stage,
)


@dataclass(frozen=True)
class SuperDropletState:
    """Detached fp64 arrays with leading axes (box, slot).

    Attributes:
        multiplicity: Represented count per slot.
        masses: Dry kg per droplet, with a trailing species axis.
        water: Water kg per droplet.
        charge: Signed elementary charges per droplet.
    """

    multiplicity: NDArray[np.float64]
    masses: NDArray[np.float64]
    water: NDArray[np.float64]
    charge: NDArray[np.float64]


@dataclass(frozen=True)
class SuperDropletCheckpoint:
    """Immutable same-plan continuation including per-box random cursors."""

    signature: str
    particles: bytes
    rng: bytes
    checksum: str


def _array(value):
    array = np.asarray(value)
    if array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError("Expected finite real arrays.")
    if array.dtype.kind in "iu" and (
        np.any(array > 2**53) or np.any(array < -(2**53))
    ):
        raise ValueError("Integer outside exact count range.")
    with np.errstate(over="ignore", under="ignore"):
        result = np.array(array, dtype=np.float64, order="C", copy=True)
    if not np.isfinite(result).all() or np.any((result == 0) & (array != 0)):
        raise ValueError("Unrepresentable fp64 input.")
    return result


def _pack(state: SuperDropletState):
    count, masses, water, charge = map(
        _array, (state.multiplicity, state.masses, state.water, state.charge)
    )
    if (
        count.ndim != 2
        or not all(count.shape)
        or masses.ndim != 3
        or masses.shape[:2] != count.shape
        or not masses.shape[2]
        or water.shape != count.shape
        or charge.shape != count.shape
    ):
        raise ValueError("Expected box, slot and trailing dry species axes.")
    packed = np.concatenate(
        (count[..., None], masses, water[..., None], charge[..., None]), axis=2
    )
    if (
        np.any(packed[:, :, :-1] < 0)
        or np.any(count > 2**53)
        or np.any(packed[count == 0] != 0)
        or np.any(~np.any(packed[count > 0, 1:-1] > 0, axis=1))
    ):
        raise ValueError("Invalid multiplicity, material or inactive slot.")
    return packed


def _time(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or value < 0
    ):
        raise ValueError("Expected finite nonnegative time_step in seconds.")
    return float(value)


@dataclass(frozen=True)
class SuperDropletKernel:
    """Select native reference pair rates with common air properties.

    Attributes:
        mechanisms: Explicit tuple of supported Warp mechanism names.
        temperature: Absolute air temperature (K).
        pressure: Air pressure (Pa).
        dissipation: Turbulent energy dissipation (m²/s³).
        fluid_density: Air density (kg/m³).
        charged_model: Named charged Brownian fit.
        hamaker_constant: Dispersion constant (J) for van der Waals.
        relative_permittivity: Dimensionless dielectric constant for dispersion.
    """

    mechanisms: tuple[str, ...]
    temperature: float
    pressure: float
    dissipation: float
    fluid_density: float
    charged_model: str = "hard_sphere"
    hamaker_constant: float | None = None
    relative_permittivity: float | None = None


def _resolve(kernel):
    if not isinstance(kernel, SuperDropletKernel):
        return _array(kernel), 0, np.empty(0), None
    forcing = _array(
        [
            kernel.temperature,
            kernel.pressure,
            kernel.dissipation,
            kernel.fluid_density,
        ]
    )
    if (
        forcing.shape != (4,)
        or np.any(forcing[[0, 1, 3]] <= 0)
        or forcing[2] < 0
        or not isinstance(kernel.mechanisms, tuple)
        or not kernel.mechanisms
    ):
        raise ValueError("Invalid native forcing or mechanism tuple.")
    config = CoagulationMechanismConfig(
        mechanisms=kernel.mechanisms,
        charged_model=kernel.charged_model,
        hamaker_constant=kernel.hamaker_constant,
        relative_permittivity=kernel.relative_permittivity,
        algorithm_mode="reference",
    )
    resolved = resolve_coagulation_mechanism_config(config)
    validate_coagulation_mechanism_capabilities(resolved)
    return None, resolved.mask | (resolved.charged_model << 8), forcing, config


class PreparedSuperDroplets:
    """Upload a fixed batch and retain its arrays on one Warp device.

    Args:
        state: Initial slots, copied on upload. Empty slots must be zero.
        density: Positive kg/m³ for each dry species followed by water.
            Wet radius follows additive material volumes.
        volume: Positive represented air volume per box (m³).
        kernel_radius: Increasing positive radius nodes (m).
        kernel: Symmetric nonnegative table (m³/s) or SuperDropletKernel.
        time_step: Prepared step duration in seconds.
        device: Explicit Warp device such as "cpu" or "cuda:0".
        seed: Nonnegative integer for independent per-box stream starts.
        multiple_collection: Permit stochastic rounding above one.

    Use from one host thread on the original Warp stream. Steps enqueue
    without inspection. Call check(), snapshot() or checkpoint() to detect
    errors. A failed step and all later queued steps leave live state and
    random cursors untouched until the error is acknowledged by inspection.
    """

    def __init__(
        self,
        state: SuperDropletState,
        *,
        density,
        volume,
        kernel_radius,
        kernel,
        time_step: float,
        device: str,
        seed: int = 0,
        multiple_collection: bool = False,
    ):
        """Validate and allocate all live and staging arrays."""
        if not isinstance(multiple_collection, bool):
            raise ValueError("multiple_collection must be boolean.")
        if type(seed) is not int or seed < 0:
            raise ValueError("Expected nonnegative integer seed.")
        self._dt = _time(time_step)
        self._multiple = int(multiple_collection)
        packed = _pack(state)
        boxes, slots, lanes = packed.shape
        density, volume, grid = map(_array, (density, volume, kernel_radius))
        table, mask, forcing, config = _resolve(kernel)
        if (
            density.shape != (lanes - 2,)
            or np.any(density <= 0)
            or volume.shape != (boxes,)
            or np.any(volume <= 0)
        ):
            raise ValueError("Expected positive densities and box volumes.")
        if (
            grid.ndim != 1
            or grid.size < 2
            or grid.size > 46341
            or np.any(grid <= 0)
            or np.any(np.diff(grid) <= 0)
            or (
                table is not None
                and (
                    table.shape != (grid.size, grid.size)
                    or np.any(table < 0)
                    or not np.array_equal(table, table.T)
                )
            )
        ):
            raise ValueError(
                "Expected increasing radius grid and symmetric kernel."
            )
        if table is None:
            table = np.empty((0, 0))
        with np.errstate(over="ignore", under="ignore"):
            cube = (packed[:, :, 1:-1] / density).sum(axis=2) / (4 * np.pi / 3)
        if not np.isfinite(cube).all() or np.any(
            (packed[:, :, 0] > 0) & (cube <= 0)
        ):
            raise ValueError("Unrepresentable particle volume.")
        self._device = wp.get_device(device)
        self._stream = self._device.stream if self._device.is_cuda else None
        self._graph = None
        self._shape = packed.shape
        key = (
            "super-droplet-v1",
            wp.__version__,
            str(self._device),
            self._device.name,
            self._shape,
            self._dt,
            self._multiple,
            config,
        )
        digest = sha256(repr(key).encode())
        for array in (volume, density, grid, table, forcing):
            digest.update(array.tobytes())
        self._signature = digest.hexdigest()
        self._buffers = s = Buffers()
        target = self._device
        s.mask = mask
        s.forcing = wp.array(forcing, dtype=wp.float64, device=target)
        if config is not None and mask & VAN_DER_WAALS_MECHANISM_FLAG:
            s.capture = prepare_capture(
                config.hamaker_constant, config.relative_permittivity, target
            )
        s.live = wp.array(packed, dtype=wp.float64, device=target)
        s.staged = wp.empty_like(s.live)
        s.volume = wp.array(volume, dtype=wp.float64, device=target)
        s.density = wp.array(density, dtype=wp.float64, device=target)
        s.grid = wp.array(grid, dtype=wp.float64, device=target)
        s.table = wp.array(table, dtype=wp.float64, device=target)
        starts = np.random.SeedSequence(seed).generate_state(
            boxes, dtype=np.uint64
        )
        s.rng = wp.array(starts, dtype=wp.uint64, device=target)
        s.cursor = wp.empty_like(s.rng)
        s.error = wp.zeros(1, dtype=int, device=target)
        s.radius = wp.empty((boxes, slots), dtype=wp.float64, device=target)
        s.bins = wp.empty((boxes, slots), dtype=int, device=target)
        s.used = wp.empty_like(s.bins)
        s.left = wp.empty_like(s.bins)
        s.right = wp.empty_like(s.bins)
        s.occupied = wp.empty((boxes, grid.size - 1), dtype=int, device=target)
        occupied_limit = min(slots, grid.size - 1)
        s.order = wp.empty(
            (boxes, occupied_limit * (occupied_limit + 1) // 2),
            dtype=int,
            device=target,
        )
        s.tape = wp.empty(0, dtype=wp.float64, device=target)

    def _guard(self):
        if self._stream is not None and self._device.stream != self._stream:
            raise RuntimeError("Use the original Warp stream.")

    def step(self) -> None:
        """Enqueue one prepared interval, replaying the graph if captured."""
        self._guard()
        if self._graph is None:
            super_droplet_step_gpu(self, self._dt)
        else:
            wp.capture_launch(self._graph, stream=self._stream)

    def capture(self) -> None:
        """Record a native CUDA step without advancing the batch."""
        self._guard()
        if self._stream is None or self._dt == 0 or self._graph is not None:
            raise ValueError(
                "Capture requires a positive uncaptured CUDA step."
            )
        self.check()
        wp.load_module(
            module=sys.modules[stage.module.name], device=self._device
        )
        with wp.ScopedCapture(stream=self._stream) as capture:
            super_droplet_step_gpu(self, self._dt)
        self._graph = capture.graph

    def check(self) -> None:
        """Read and acknowledge a pending rejection, raising ValueError."""
        self._guard()
        error = int(self._buffers.error.numpy()[0])
        if error:
            self._buffers.error.zero_()
            raise ValueError(
                (
                    "",
                    "Invalid collision intensity.",
                    "Collection exceeds capacity. Reduce time_step.",
                    "Unrepresentable transfer.",
                    "Draw tape exhausted.",
                )[error]
            )

    def snapshot(self) -> SuperDropletState:
        """Check status and download a detached state."""
        self.check()
        data = self._buffers.live.numpy().copy()
        return SuperDropletState(
            data[:, :, 0], data[:, :, 1:-2], data[:, :, -2], data[:, :, -1]
        )

    def checkpoint(self) -> SuperDropletCheckpoint:
        """Download exact state and RNG bytes after checking queued steps."""
        self.check()
        data = self._buffers.live.numpy().tobytes()
        rng = self._buffers.rng.numpy().tobytes()
        checksum = sha256(self._signature.encode() + data + rng).hexdigest()
        return SuperDropletCheckpoint(self._signature, data, rng, checksum)

    def restore(self, checkpoint: SuperDropletCheckpoint) -> None:
        """Replace state in place from a trusted compatible checkpoint."""
        self._guard()
        data, rng = checkpoint.particles, checkpoint.rng
        if (
            checkpoint.signature != self._signature
            or len(data) != 8 * np.prod(self._shape)
            or len(rng) != 8 * self._shape[0]
            or sha256(self._signature.encode() + data + rng).hexdigest()
            != checkpoint.checksum
        ):
            raise ValueError(
                "Incompatible or corrupt super-droplet checkpoint."
            )
        self.check()
        self._buffers.live.assign(
            np.frombuffer(data, np.float64).reshape(self._shape).copy()
        )
        self._buffers.rng.assign(np.frombuffer(rng, np.uint64).copy())


def super_droplet_step_gpu(
    plan: PreparedSuperDroplets, time_step: float
) -> None:
    """Enqueue one direct interval (s) on a resident batch without replay.

    A zero interval consumes no draws. Inspect plan.check() after a sequence
    to detect failed trials. No host readbacks occur during submission.
    """
    dt = _time(time_step)
    plan._guard()
    if dt:
        wp.launch(
            stage,
            dim=plan._shape[0],
            inputs=[plan._buffers, wp.float64(dt), plan._multiple],
            device=plan._device,
        )
        wp.launch(
            commit,
            dim=plan._shape[:2],
            inputs=[plan._buffers],
            device=plan._device,
        )
