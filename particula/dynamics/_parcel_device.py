"""Explicit CUDA storage and transfer accounting for one parcel interval."""

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np
import warp as wp

from particula.dynamics._parcel_forcing import ParcelBatch
from particula.gpu.conversion import (
    to_warp_environment_data,
    to_warp_gas_data,
    to_warp_particle_data,
)
from particula.gpu.kernels import _forced_ledger as ledger
from particula.gpu.warp_types import WarpParticleData

DEVICE = "cuda:0"
PARTICLE = ("masses", "population", "charge", "density", "volume")
GAS = ("molar_mass", "concentration", "vapor_pressure", "partitioning")
ENVIRONMENT = ("temperature", "pressure", "saturation_ratio")


@dataclass(frozen=True)
class Operation:
    """One explicit transfer, stream barrier or launch in submission order."""

    action: str
    name: str
    nbytes: int = 0
    threads: int = 0


def _bytes(array):
    return array.size * (4 if array.dtype == wp.int32 else 8)


class Storage:
    """Bound cumulative payload allocations, even for reclaimed temporaries."""

    def __init__(self, limit, stream, allocated=0, operations=()):
        self.limit = limit
        self.stream = stream
        self.allocated = allocated
        self.operations: list[Operation] = list(operations)

    def reserve(self, size):
        if self.allocated + size > self.limit:
            raise RuntimeError("exhausted max_device_bytes")
        self.allocated += size

    def array(self, size, dtype=wp.float64, *, zero=False):
        self.reserve(int(np.prod(size)) * (4 if dtype == wp.int32 else 8))
        return (wp.zeros if zero else wp.empty)(
            size, dtype=dtype, device=DEVICE
        )

    def send(self, name, values, dtype=wp.float64):
        host = np.ascontiguousarray(
            values, dtype=np.int32 if dtype == wp.int32 else np.float64
        )
        self.reserve(host.nbytes)
        self.operations.append(Operation("H2D", name, host.nbytes))
        return wp.array(host, dtype=dtype, device=DEVICE, copy=True)

    def clone(self, name, array):
        self.reserve(_bytes(array))
        self.operations.append(Operation("D2D", name, _bytes(array)))
        return wp.clone(array)

    def barrier(self, name):
        wp.synchronize_stream(self.stream)
        self.operations.append(Operation("barrier", name))

    def read(self, name, array):
        host = wp.empty(array.shape, dtype=array.dtype, device="cpu")
        if array.size:
            wp.copy(host, array, stream=self.stream)
            self.operations.append(Operation("D2H", name, _bytes(array)))
            self.barrier(name)
        return host.numpy().copy()

    def launch(self, kernel, size, *args):
        try:
            wp.launch(
                kernel,
                dim=size,
                inputs=list(args),
                device=DEVICE,
                stream=self.stream,
                record_tape=False,
            )
        except Exception as exc:
            raise RuntimeError(f"CUDA {kernel.key} failed: {exc}") from exc
        self.operations.append(Operation("launch", kernel.key, threads=size))


@dataclass(frozen=True)
class CudaParcelBatch:
    """Owned CUDA mirrors bound to one detached native boundary and stream."""

    particles: Any
    gas: Any
    environment: Any
    _native: ParcelBatch
    _bindings: tuple
    _storage: Storage
    device: str = DEVICE

    @property
    def operations(self):
        """Return the initial upload and validation-copy records."""
        return tuple(self._storage.operations)

    def begin(self):
        """Reject foreign views, swapped fields and in-place edits on device."""
        previous = self._storage
        io = Storage(
            previous.limit, previous.stream, previous.allocated, self.operations
        )
        flag = io.array(1, wp.int32, zero=True)
        if self.device != DEVICE or self.particles.distribution_kind != 1:
            raise ValueError("invalid CUDA particle binding")
        for group, name, ptr, expected in self._bindings:
            actual = getattr(getattr(self, group), name)
            if (
                actual.ptr != ptr
                or actual.device != expected.device
                or actual.shape != expected.shape
                or not actual.is_contiguous
                or actual.dtype != expected.dtype
            ):
                raise ValueError(f"changed CUDA binding: {name}")
            kernel = (
                ledger.check_int_binding
                if actual.dtype == wp.int32
                else ledger.check_binding
            )
            io.launch(
                kernel, actual.size, actual.flatten(), expected.flatten(), flag
            )
        if io.read("binding", flag)[0]:
            raise ValueError("stale CUDA input mirror")
        return io


def upload(batch, limit):
    """Use native Warp converters with a preflight including auxiliary lanes."""
    if type(limit) is not int or limit <= 0:
        raise ValueError("max_device_bytes must be a positive integer")
    native = deepcopy(batch)
    p, g, e = native.state.particles, native.state.gas, native.state.environment
    if p.distribution_type != "discrete":
        raise ValueError("require discrete particle storage")
    total = sum(
        getattr(obj, name).size * 8
        for obj, names in ((p, PARTICLE), (g, GAS[:2]), (e, ENVIRONMENT))
        for name in names
    )
    total += 12 * g.concentration.size
    if 2 * total > limit or total >= 2**31:
        raise ValueError(
            "CUDA mirrors exceed max_device_bytes or indexing range"
        )
    device = wp.get_device(DEVICE)
    if not device.is_cuda or device.ordinal != 0:
        raise ValueError("expected device='cuda:0'")
    io = Storage(limit, wp.get_stream(device), total)
    particles = to_warp_particle_data(p, device=DEVICE)
    gas = to_warp_gas_data(g, device=DEVICE)
    environment = to_warp_environment_data(e, device=DEVICE)
    bindings = []
    for group, obj, fields in (
        ("particles", particles, PARTICLE),
        ("gas", gas, GAS),
        ("environment", environment, ENVIRONMENT),
    ):
        for name in fields:
            value = getattr(obj, name)
            io.operations.append(Operation("H2D", name, _bytes(value)))
            bindings.append((group, name, value.ptr, value))
    sealed = tuple(
        (group, name, ptr, io.clone(name, value))
        for group, name, ptr, value in bindings
    )
    io.barrier("upload")
    return CudaParcelBatch(particles, gas, environment, native, sealed, io)


def detached(io, source):
    """Clone the complete particle storage, including inert and padding rows."""
    result = WarpParticleData()
    result.distribution_kind = source.distribution_kind
    for name in PARTICLE:
        setattr(result, name, io.clone(name, getattr(source, name)))
    return result
