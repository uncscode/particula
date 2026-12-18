"""Private fp64 Brownian pair pass for the finite two-material window.

This is the G1 disjoint pair law measured in studies/sd-g2. All charges
are zero. The host owns matching, transport, admission and publication.
"""

import sys
from math import pi
from typing import no_type_check

import numpy as np
import warp as wp
from numpy.typing import NDArray

from particula.particles.particle_data import ParticleData


@no_type_check
@wp.kernel(enable_backward=False)
def _collide(  # noqa: C901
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
        w[a] = w[a] - batch
        for lane in range(2):
            mass[b, lane] = mass[b, lane] + mass[a, lane]
        if tie:
            w[a] = wp.floor(batch / wp.float64(2.0))
            w[b] = batch - w[a]
            for lane in range(2):
                mass[a, lane] = mass[b, lane]
            if w[a] == zero:
                for lane in range(2):
                    mass[a, lane] = zero


def _device():
    """Require the device and Warp version used for the private replay."""
    options = wp.get_module_options(sys.modules[__name__])
    if (
        options.get("fuse_fp") is not True
        or options.get("fast_math") is not False
    ):
        raise ValueError("unverified Brownian floating-point options")
    device = wp.get_device("cuda:0")
    if (
        not device.is_cuda
        or device.arch != 120
        or device.name != "NVIDIA GeForce RTX 5060"
        or wp.__version__ != "1.11.1"
    ):
        raise ValueError("unverified Brownian CUDA configuration")
    return device


def _readback(destination: NDArray[np.float64], source: wp.array) -> None:
    """Copy one synchronized field into the unpublished host candidate."""
    np.copyto(destination, source.numpy())


def _cuda_pass(
    state: ParticleData,
    pairs: NDArray[np.intp],
    tickets: NDArray[np.float64],
    props: NDArray[np.float64],
    factor: int,
    h: float,
    bound: float,
) -> NDArray[np.float64]:
    """Synchronously update detached host arrays via detached CUDA buffers.

    Return K [m³/s], probability and represented debit in pair order.
    Only the private window owner supplies disjoint indices and validated
    SI inputs. A failed lane invalidates this entire staged output.
    """
    device = _device()
    arrays: list[wp.array] = [
        wp.array(a, device=device, copy=True)
        for a in (pairs, tickets, props, state.population[0], state.masses[0])
    ]
    result = wp.empty((len(tickets), 3), dtype=wp.float64, device=device)
    wp.launch(
        _collide,
        dim=len(tickets),
        inputs=[
            *arrays[:3],
            float(factor),
            float(state.volume[0]),
            h,
            pi,
            bound,
            *arrays[3:],
            result,
        ],
        device=device,
    )
    wp.synchronize_device(device)
    _readback(state.population[0], arrays[3])
    _readback(state.masses[0], arrays[4])
    return result.numpy().copy()
