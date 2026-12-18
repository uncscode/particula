"""Private finite Brownian window for the measured G2 initial conditions.

Only the alternating neutral two-material box in studies/sd-g2/protocol.md
is admitted. Host matching follows Shima et al. (2009), with at most one
collection per pair. The same Fuchs transport and grouped admission are
used on both paths. No public runnable or resident checkpoint is implied.
"""

import hashlib
import json
import sys
from copy import deepcopy
from dataclasses import dataclass, field, replace
from fractions import Fraction
from math import pi
from typing import Literal, NamedTuple

import numpy as np

from particula.dynamics.coagulation.brownian_kernel import (
    _get_brownian_transport,
)
from particula.dynamics.coagulation.particle_resolved_step import (
    _super_droplet as sd,
)
from particula.dynamics.coagulation.particle_resolved_step import (
    _super_droplet_brownian as brown,
)
from particula.particles.particle_data import ParticleData

_Backend = Literal["numpy", "cuda:0"]
_Sampler = Literal["pcg64", "supplied"]
_Schedule = tuple[sd._Indices, sd._Values]
_VOLUME = 8192 / 1e13
_DENSITY = 1400.0
_MASS = 4 * pi / 3 * _DENSITY * (10e-9) ** 3
_INVENTORY = np.array([4096 * _MASS, 4096 * 8 * _MASS])
_LAW = "G2-v1/293K/101325Pa/PCG64/permutation-random/numpy-2.3.4"
_SUPPLIED = "supplied-v1/293K/101325Pa/adjacent-pairs/numpy"


def _identity(sampler: _Sampler, backend: _Backend) -> str:
    """Identify a local stream contract, including its numerical runtime."""
    if backend not in ("numpy", "cuda:0"):
        raise ValueError("expected explicit numpy or cuda:0")
    if type(sampler) is not str or sampler not in ("pcg64", "supplied"):
        raise ValueError("unknown Brownian sampler")
    if sampler == "supplied" and backend != "numpy":
        raise ValueError("supplied schedules require numpy")
    law = _LAW if sampler == "pcg64" else _SUPPLIED
    device = (
        "/warp-1.11.1/RTX5060-sm120/fuse_fp=1/fast_math=0"
        if backend == "cuda:0"
        else ""
    )
    return (
        f"{law}/{sys.implementation.name}-{sys.version.split()[0]}"
        f"/{np.__version__}/{sys.byteorder}/{np.dtype(np.intp).itemsize}"
        f"/{backend}{device}"
    )


class _Inspection(ParticleData):
    """Detached output, including when a pass made no collections."""

    def copy(self) -> "_Inspection":
        """Keep the inspection marker when copying the arrays."""
        return deepcopy(self)


class _Totals(NamedTuple):
    """Validated member count, species masses (kg) and material volume (m³)."""

    members: int
    species: tuple[float, float]
    volume: float

    @classmethod
    def freeze(cls, inventory: sd._Inventory) -> "_Totals":
        """Detach both lanes without retaining a mutable NumPy array."""
        a, b = inventory.species
        return cls(inventory.members, (float(a), float(b)), inventory.volume)

    def inventory(self) -> sd._Inventory:
        """Recover the prior pass totals. Preflight requires neutral slots."""
        return sd._Inventory(
            self.members, np.array(self.species), self.volume, Fraction()
        )


@dataclass(frozen=True, slots=True)
class _Window:
    """In-memory checkpoint. Only the private constructors create these.

    Clock and stream identity are part of the saved state. The digest
    catches accidental edits. This is not a reader for untrusted data.
    """

    box_id: int
    weight: int
    passes: int
    backend: _Backend
    identity: str
    completed: int
    stream: bytes = field(repr=False)
    counts: bytes = field(repr=False)
    masses: bytes = field(repr=False)
    totals: _Totals
    checksum: bytes = field(default=b"", repr=False)

    @property
    def time(self) -> float:
        """Return cumulative simulated seconds since initialization."""
        return self.completed * (40.0 / self.passes)

    def _digest(self) -> bytes:
        identity = (
            self.identity,
            self.backend,
            self.box_id,
            self.weight,
            self.passes,
            self.completed,
            self.totals,
        )
        digest = hashlib.sha256(json.dumps(identity).encode())
        for content in (self.stream, self.counts, self.masses):
            digest.update(len(content).to_bytes(8, "little"))
            digest.update(content)
        return digest.digest()

    def snapshot(self) -> ParticleData:
        """Detach arrays in SI units without advancing time or the stream."""
        if self.checksum != self._digest():
            raise ValueError("inconsistent Brownian checkpoint")
        n = 8192 // self.weight
        return _Inspection(
            population=np.frombuffer(self.counts).reshape(1, n).copy(),
            masses=np.frombuffer(self.masses).reshape(1, n, 2).copy(),
            charge=np.zeros((1, n)),
            volume=np.array([_VOLUME]),
            density=np.full(2, _DENSITY),
            distribution_type="particle_resolved",
        )


@dataclass(frozen=True, slots=True)
class _Pass:
    """Detached next checkpoint and per-pass diagnostics in matching order."""

    window: _Window
    pairs: sd._Indices
    tickets: sd._Values
    # Columns are pair kernel [m³/s], probability, represented loss.
    data: sd._Values
    bound: float


def _save(
    window: _Window, state: ParticleData, rng: np.random.Generator | None
) -> _Window:
    saved = replace(
        window,
        stream=(
            json.dumps(rng.bit_generator.state, sort_keys=True).encode()
            if rng is not None
            else b""
        ),
        counts=state.population.tobytes(),
        masses=state.masses.tobytes(),
    )
    return replace(saved, checksum=saved._digest())


def _runtime(backend: _Backend) -> None:
    if (
        sys.version_info[:3] != (3, 12, 12)
        or sys.byteorder != "little"
        or np.__version__ != "2.3.4"
        or np.dtype(np.intp).itemsize != 8
    ):
        raise ValueError("unverified Brownian permutation runtime")
    if backend == "cuda:0":
        from particula.gpu.kernels._super_droplet_window import _device

        _device()


def _initial_box(
    particle: ParticleData,
) -> tuple[ParticleData, int, _Totals]:
    """Validate and detach the exact initial inventory and its weight."""
    if isinstance(particle, _Inspection):
        raise ValueError("snapshot cannot serve as an initial Brownian box")
    if (
        not isinstance(particle, ParticleData)
        or particle.volume.shape != (1,)
        or particle.population.size == 0
    ):
        raise ValueError("expected one nonempty box")
    sd._preflight(particle, False, None)
    arrays = (
        particle.population,
        particle.masses,
        particle.charge,
        particle.density,
        particle.volume,
    )
    if any(
        type(x) is not np.ndarray
        or x.dtype != np.float64
        or not x.flags.owndata
        or not x.flags.c_contiguous
        for x in arrays
    ):
        raise TypeError("expected independent owned fp64 arrays")
    # Runtime initialization may release the GIL. Validate and save the
    # same detached values, including the sign bit of every zero.
    particle = ParticleData.copy(particle)
    before = sd._preflight(particle, False, None)
    if np.signbit(particle.masses).any() or np.signbit(particle.charge).any():
        raise ValueError("expected canonical positive zeros")
    weight = int(particle.population[0, 0])
    if (
        before.members != 8192
        or particle.n_species != 2
        or particle.volume[0] != _VOLUME
        or not np.all(particle.density == _DENSITY)
        or weight not in (1, 2, 4)
        or not np.all(particle.population == weight)
        or not np.all(particle.masses[0, ::2] == [_MASS, 0.0])
        or not np.all(particle.masses[0, 1::2] == [0.0, 8 * _MASS])
    ):
        raise ValueError("unsupported initial Brownian box")
    return particle, weight, _Totals.freeze(before)


def _start(
    particle: ParticleData,
    *,
    box_id: int,
    backend: _Backend,
    sampler: _Sampler,
    time_step: float,
    temperature: float,
    pressure: float,
) -> _Window:
    """Copy a new G2 box and initialize its ID-specific stream.

    Args:
        particle: One native resolved box of alternating 10 and 20 nm
            radii, with weights 1, 2 or 4 and per-member masses in kg.
        box_id: Stable unsigned 32-bit stream index, independent of order.
            IDs 0 through 255 reuse the corresponding G2 scoring streams
            for this weight and step size. Reserve disjoint IDs for new work.
        backend: Explicit NumPy or synchronous host-fed CUDA path.
        sampler: "pcg64" for pinned matching or "supplied" for local
            deterministic NumPy fixtures without a random stream.
        time_step: Fixed duration in seconds, 1.25 or 0.625.
        temperature: Air temperature, 293 K.
        pressure: Air pressure, 101325 Pa.

    Returns:
        A detached checkpoint at time zero for this particular inventory.

    Raises:
        ValueError: Unsupported initial conditions or runtime.
        TypeError: Invalid particle storage or scalar type.
        ImportError: CUDA requested without the Warp dependency.
        RuntimeError: Warp failed to initialize the requested device.
    """
    if type(box_id) is not int or not 0 <= box_id < 2**32:
        raise ValueError("invalid box ID")
    for value in (time_step, temperature, pressure):
        if type(value) not in (float, int, np.float64):
            raise TypeError("expected real scalar window controls")
    if (
        time_step not in (1.25, 0.625)
        or temperature != 293
        or pressure != 101325
        or type(backend) is not str
    ):
        raise ValueError("unsupported Brownian schedule or forcing")
    particle, weight, totals = _initial_box(particle)
    identity = _identity(sampler, backend)
    passes = int(40 / time_step)
    rng = None
    if sampler == "pcg64":
        _runtime(backend)
        seed = [0x47324201, 2, weight, passes, box_id]
        rng = np.random.Generator(np.random.PCG64(seed))
    initial = _Window(
        box_id, weight, passes, backend, identity, 0, b"", b"", b"", totals
    )
    return _save(initial, particle, rng)


def _numpy_pass(
    state: ParticleData,
    pairs: sd._Indices,
    tickets: sd._Values,
    props: sd._Values,
    factor: int,
    h: float,
    bound: float,
) -> sd._Values:
    """Apply exactly the measured vector expression on staged arrays."""
    i, j = pairs.T
    w = state.population[0]
    k = brown._kernel((props[0], props[1], props[2], props[3]), i, j)
    p = factor * k * np.maximum(w[i], w[j]) / _VOLUME * h
    if not np.all((p > 2**-52) & (p <= bound)):
        raise ValueError("unsupported probability")
    chosen = tickets < p
    batch = np.where(chosen, np.minimum(w[i], w[j]), 0)
    sd._collect(state, pairs[chosen])
    return np.column_stack((k, p, batch))


def _check_resume(window: _Window, sampler: _Sampler) -> None:
    """Reject a changed law, runtime, checkpoint or clock before any draw."""
    if type(window) is not _Window:
        raise TypeError("expected Brownian checkpoint")
    if (
        window.checksum != window._digest()
        or window.identity != _identity(sampler, window.backend)
        or bool(window.stream) != (sampler == "pcg64")
    ):
        raise ValueError("incompatible Brownian checkpoint")
    if not 0 <= window.completed < window.passes:
        raise ValueError("Brownian window ends at 40 s")
    if sampler == "pcg64":
        _runtime(window.backend)


def _supplied_draw(active: sd._Indices, schedule: _Schedule) -> _Schedule:
    """Detach a full permutation of active slots and one ticket per pair."""
    order, tickets = schedule
    if (
        type(order) is not np.ndarray
        or order.dtype != np.intp
        or type(tickets) is not np.ndarray
        or tickets.dtype != np.float64
    ):
        raise TypeError("expected intp permutation and float64 tickets")
    if order.shape != active.shape or tickets.shape != (len(active) // 2,):
        raise ValueError("inconsistent schedule shape")
    order, tickets = order.copy(), tickets.copy()
    if not np.array_equal(np.sort(order), active):
        raise ValueError("expected permutation of active slots")
    if not np.all((0 <= tickets) & (tickets < 1)):
        raise ValueError("tickets outside [0, 1)")
    return sd._matching(order).copy(), tickets


def _step(window: _Window, schedule: _Schedule | None = None) -> _Pass:
    """Operate only on detached state and a private copy of the PCG64 stream."""
    _check_resume(window, "pcg64" if schedule is None else "supplied")
    state = window.snapshot()
    # Initialization and every completed pass validate the exact state
    # sealed with these totals. The snapshot has fresh, independent arrays.
    before = window.totals.inventory()
    w = state.population[0].copy()
    active = np.flatnonzero(w)
    factor = sd._factor(len(active))
    if not factor:
        raise ValueError("depleted beyond the measured domain")
    h = 40.0 / window.passes
    with np.errstate(all="raise"):
        radius = state.radii[0, active]
        d, g, v = _get_brownian_transport(
            radius, state.total_mass[0, active], 293.0, 101325.0
        )
        properties = radius, d, abs(g), v
        if not all(np.all((x > 1e-60) & (x < 1e60)) for x in properties):
            raise ValueError("unsupported Brownian transport")
        kernels, counts = brown._bounds(properties, w[active], "grouped")
        props = np.zeros((4, len(w)))
        props[:, active] = properties
        # Admission uses group bounds, while selection uses original slot IDs.
        slots = props[0], props[1], props[2], props[3]
        law = sd._PairLaw(
            lambda i, j: brown._kernel(slots, i, j), kernels, counts
        )
        bound = sd._admit(law, factor, h, _VOLUME, 0.25)

    rng = None
    if schedule is None:
        rng = np.random.Generator(np.random.PCG64(0))
        rng.bit_generator.state = json.loads(window.stream)
        pairs = sd._matching(rng.permutation(active)).copy()
        tickets = rng.random(len(pairs))
    else:
        pairs, tickets = _supplied_draw(active, schedule)
    apply = _numpy_pass
    if window.backend == "cuda:0":
        from particula.gpu.kernels._super_droplet_window import _cuda_pass

        apply = _cuda_pass
    data = apply(state, pairs, tickets, props, factor, h, bound)
    k, p, debit = data.T
    i, j = pairs.T
    expected = np.where(tickets < p, np.minimum(w[i], w[j]), 0)
    if not np.all((k > 0) & (k <= kernels.max())):
        raise ValueError("unsupported Brownian rate")
    if not np.all((p > 2**-52) & (p <= bound)):
        raise ValueError("unsupported probability")
    if not np.array_equal(expected, debit):
        raise ArithmeticError("invalid Brownian acceptance or transfer")
    after = sd._preflight(state, False, None)
    sd._check_conservation(before, after, int(debit.sum()))
    if (
        not np.allclose(after.species, _INVENTORY, rtol=2e-12, atol=0)
        or not np.isclose(
            after.volume, _INVENTORY.sum() / _DENSITY, rtol=2e-12, atol=0
        )
        or state.population.max() > window.weight
    ):
        raise ArithmeticError("Brownian window inventory drift")
    next_window = replace(
        window, completed=window.completed + 1, totals=_Totals.freeze(after)
    )
    saved = _save(next_window, state, rng)
    return _Pass(saved, pairs, tickets, data, bound)


def _advance(windows: tuple[_Window, ...]) -> tuple[_Pass, ...]:
    """Stage one pass per distinct box and return only a complete batch.

    The input checkpoints retain all stream, clock and particle data.
    To resume, supply the returned windows in any order. An empty batch
    is a no-op. Retry from the inputs only with a healthy device context.
    """
    if type(windows) is not tuple or any(
        type(x) is not _Window for x in windows
    ):
        raise TypeError("expected a tuple of Brownian checkpoints")
    if len({x.box_id for x in windows}) != len(windows):
        raise ValueError("duplicate box ID")
    # Validate the entire batch before drawing even from a staged stream.
    for window in windows:
        _check_resume(window, "pcg64")
    return tuple(_step(window) for window in windows)
