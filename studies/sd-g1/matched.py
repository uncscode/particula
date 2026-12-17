"""Study-only detached Brownian passes. Host matching, two material lanes."""

from dataclasses import dataclass
from math import fsum, pi
from time import perf_counter

import numpy as np
import warp as wp
from particula.dynamics.coagulation.brownian_kernel import (
    _get_brownian_transport,
)
from particula.dynamics.coagulation.coagulation_strategy import (
    _native_validation as native,
)
from particula.dynamics.coagulation.particle_resolved_step import (
    _super_droplet as sd,
)
from particula.dynamics.coagulation.particle_resolved_step import (
    _super_droplet_brownian as brown,
)
from particula.particles.particle_data import ParticleData

T, P, RHO = 293.0, 101325.0, 1400.0
MASS = 4 * pi / 3 * RHO * (10e-9) ** 3


def box(weights, volume, masses=None, charge=None):
    """Build one independently owned SI box."""
    w = np.asarray(weights, dtype=float)
    if masses is None:
        masses = np.zeros((len(w), 2))
        masses[::2, 0] = MASS
        masses[1::2, 1] = MASS
        masses[w == 0] = 0
    return ParticleData(
        masses=masses[None].copy(),
        population=w[None].copy(),
        charge=np.zeros((1, len(w)))
        if charge is None
        else np.array([charge], float),
        density=np.full(2, RHO),
        volume=np.array([volume], float),
        distribution_type="particle_resolved",
    )


class Clock(dict):
    """Accumulate synchronized phase wall seconds, including repeated passes."""

    def __init__(self):
        """Start timing."""
        super().__init__()
        self.start = self.previous = perf_counter()

    def mark(self, name):
        """Finish the previous phase."""
        now = perf_counter()
        self[name] = self.get(name, 0) + now - self.previous
        self.previous = now


@wp.kernel(enable_backward=False)
def collide(  # noqa: C901
    pairs: wp.array2d(dtype=wp.int64),
    ticket: wp.array(dtype=wp.float64),
    props: wp.array2d(dtype=wp.float64),
    factor: wp.float64,
    volume: wp.float64,
    h: wp.float64,
    circle: wp.float64,
    bound: wp.float64,
    w: wp.array(dtype=wp.float64),
    mass: wp.array2d(dtype=wp.float64),
    z: wp.array(dtype=wp.float64),
    result: wp.array2d(dtype=wp.float64),
):
    """Evaluate and update one disjoint pair in detached buffers."""
    k = wp.tid()
    i = pairs[k, 0]
    j = pairs[k, 1]
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    r = props[0, i] + props[0, j]
    d = props[1, i] + props[1, j]
    g = wp.sqrt(props[2, i] * props[2, i] + props[2, j] * props[2, j])
    speed = wp.sqrt(props[3, i] * props[3, i] + props[3, j] * props[3, j])
    diff = wp.float64(4.0) * circle * d * (r + g)
    ballistic = circle * (r * r) * speed
    rate = one / (one / diff + one / ballistic)
    prob = factor * rate * wp.max(w[i], w[j]) / volume * h
    result[k, 0] = rate
    result[k, 1] = prob
    result[k, 2] = zero
    if not (prob > wp.float64(2.220446049250313e-16) and prob <= bound):
        result[k, 2] = -one
        return
    if ticket[k] < prob:
        tie = w[i] == w[j]
        a = i
        b = j
        if w[i] < w[j] or (tie and i > j):
            a = j
            b = i
        batch = wp.min(w[i], w[j])
        result[k, 2] = batch
        total = z[a] + z[b]
        if wp.abs(z[a]) >= wp.abs(z[b]):
            if total - z[a] != z[b]:
                result[k, 2] = -one
                return
        else:
            if total - z[b] != z[a]:
                result[k, 2] = -one
                return
        w[a] = w[a] - batch
        z[b] = total
        for lane in range(2):
            mass[b, lane] = mass[b, lane] + mass[a, lane]
        if tie:
            w[a] = wp.floor(batch / wp.float64(2.0))
            w[b] = batch - w[a]
            z[a] = total
            for lane in range(2):
                mass[a, lane] = mass[b, lane]
            if w[a] == zero:
                z[a] = zero
                for lane in range(2):
                    mass[a, lane] = zero


def warp_pass(device, candidate, pairs, u, props, factor, h, bound, clock):
    """Upload, launch and retrieve synchronously."""

    def upload(a):
        """Copy one host array to owned backend storage."""
        return wp.array(a, device=device, copy=True)

    arrays = [upload(a) for a in (pairs, u, props)]
    out = [
        upload(a[0])
        for a in (candidate.population, candidate.masses, candidate.charge)
    ]
    result = wp.empty((len(u), 3), dtype=wp.float64, device=device)
    wp.synchronize_device(device)
    clock.mark("upload")
    wp.launch(
        collide,
        dim=len(u),
        inputs=[
            *arrays,
            float(factor),
            float(candidate.volume[0]),
            h,
            pi,
            bound,
            *out,
            result,
        ],
        device=device,
    )
    wp.synchronize_device(device)
    clock.mark("kernel")
    for dst, source in zip(
        (candidate.population, candidate.masses, candidate.charge),
        out,
        strict=True,
    ):
        np.copyto(dst[0], source.numpy())
    data = result.numpy().copy()
    wp.synchronize_device(device)
    clock.mark("readback")
    return data


def numpy_pass(candidate, pairs, u, props, factor, h, bound):
    """Use vector rates and the original collection rule."""
    a, b = pairs.T
    w = candidate.population[0]
    k = brown._kernel(tuple(props), a, b)
    p = factor * k * np.maximum(w[a], w[b]) / candidate.volume[0] * h
    if not np.all((p > 2**-52) & (p <= bound)):
        raise ValueError("unsupported probability")
    chosen = u < p
    batch = np.where(chosen, np.minimum(w[a], w[b]), 0)
    sd._collect(candidate, pairs[chosen])
    return np.column_stack((k, p, batch))


@dataclass
class Pass:
    """Store detached outputs for comparison."""

    state: ParticleData
    pairs: np.ndarray
    tickets: np.ndarray
    data: np.ndarray
    bound: float


def check_draw(active, perm, u):
    """Validate original storage and return owned pairs and tickets."""
    if (
        type(perm) is not np.ndarray
        or type(u) is not np.ndarray
        or np.shares_memory(perm, u)
        or perm.dtype != np.int64
        or perm.shape != active.shape
        or u.dtype != np.float64
        or u.shape != (len(active) // 2,)
    ):
        raise ValueError("invalid schedule")
    # Even contiguous draws can be borrowed views into the physical box.
    order = perm.copy()
    tickets = u.copy()
    if not np.array_equal(np.sort(order), active) or not np.all(
        (tickets >= 0) & (tickets < 1)
    ):
        raise ValueError("invalid schedule")
    return order[: 2 * len(tickets)].reshape(-1, 2).copy(), tickets


def validate(particle):
    """Restrict storage, charges and material width before admission."""
    arrays = (
        particle.population,
        particle.masses,
        particle.charge,
        particle.density,
        particle.volume,
    )
    if (
        particle.distribution_type != "particle_resolved"
        or particle.n_species != 2
        or len(particle.volume) != 1
        or any(
            type(x) is not np.ndarray
            or x.dtype != float
            or not x.flags.owndata
            or not x.flags.c_contiguous
            or not np.isfinite(x).all()
            for x in arrays
        )
        or any(x is y for i, x in enumerate(arrays) for y in arrays[:i])
        or np.any(particle.charge != np.floor(particle.charge))
    ):
        raise ValueError("unsupported study storage or charge")
    return sd._preflight(particle, True, None)


def advance(source, h, rng, device, clock, injected=None):
    """Publish only a checked detached result. Restore PCG64 on any error."""
    native.positive_scalar(h, "h", zero_allowed=True)
    if h and not float(h):
        raise ValueError("pass control underflowed")
    h = float(h)
    if not isinstance(rng, np.random.Generator):
        raise TypeError("expected a NumPy generator")
    if device not in ("numpy", "cpu", "cuda:0"):
        raise ValueError("invalid controls")
    before = validate(source)
    # Bound the rate chain away from subnormal division and keep the
    # sum of batch debits in the consecutive integer range of binary64.
    if before.members >= 2**53 or not 1e-100 <= source.volume[0] <= 1e100:
        raise ValueError("unsupported population or volume")
    w = source.population[0]
    active = np.flatnonzero(w)
    factor = sd._factor(len(active))
    if not factor or not h:
        return Pass(
            source.copy(),
            np.empty((0, 2), int),
            np.empty(0),
            np.empty((0, 3)),
            0.0,
        )
    with np.errstate(all="raise"):
        r = source.radii[0, active]
        d, g, v = _get_brownian_transport(r, source.total_mass[0, active], T, P)
        props = (r, d, abs(g), v)
        if not all(
            np.isfinite(x).all() and np.all((x > 1e-60) & (x < 1e60))
            for x in props
        ):
            raise ValueError("unsupported transport")
        kernels, counts = brown._bounds(props, w[active], "grouped")
        law = sd._PairLaw(brown._kernel, kernels, counts)
        bound = sd._admit(law, factor, h, float(source.volume[0]), 0.25)
        transport = np.zeros((4, len(w)))
        transport[:, active] = props
    candidate = source.copy()
    clock.mark("preflight")
    checkpoint = rng.bit_generator.state
    try:
        perm, u = (
            (rng.permutation(active), rng.random(len(active) // 2))
            if injected is None
            else injected
        )
        pairs, u = check_draw(active, perm, u)
        clock.mark("generation")
        if device == "numpy":
            data = numpy_pass(candidate, pairs, u, transport, factor, h, bound)
            clock.mark("kernel")
        else:
            data = warp_pass(
                device, candidate, pairs, u, transport, factor, h, bound, clock
            )
        k, p, batch = data.T
        if (
            not np.all(np.isfinite(data))
            or np.any(batch < 0)
            or not np.all(
                (k > 0) & (k <= kernels.max()) & (p > 2**-52) & (p <= bound)
            )
        ):
            raise ValueError("unsupported probability or charge")
        a, b = pairs.T
        np.testing.assert_array_equal(
            batch, np.where(u < p, np.minimum(w[a], w[b]), 0)
        )
        sd._check_conservation(before, validate(candidate), int(fsum(batch)))
        clock.mark("checks")
        return Pass(candidate, pairs, u, data, bound)
    except BaseException:
        rng.bit_generator.state = checkpoint
        raise
