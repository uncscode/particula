"""Timing-only resident stages for the four-unit-member chamber."""

from math import fsum, pi

import metrics_gpu
import numpy as np
import warp as wp
from coupled import AIR_PATH, KT
from growth import DIFFUSIVITY, SATURATION, VAPOR_PATH, VISCOSITY
from particula.gpu.dynamics.coagulation_funcs import (
    brownian_kernel_pair_wp,
    g_collection_term_wp,
    particle_mean_free_path_wp,
)
from particula.gpu.kernels._condensation_opt import (
    _serial_scale_finalize_apply_couple as _apply,
)
from particula.gpu.properties.particle_properties import (
    cunningham_slip_correction_wp,
    vapor_transition_correction_wp,
)
from pilot import END, FILM, GAS, TAGS, UNIT, VOLUME
from scipy.constants import R

DEVICE = "cuda:0"
ORDERS = ("CG", "GC", "GCG")
LEVELS = (128, 256)
VARIANTS = ("base", "collision", "growth", "cycle")
_D = wp.float64
_Mass = wp.array3d(dtype=_D)
_Rows = wp.array2d(dtype=_D)
_VOL = wp.constant(_D(VOLUME))
_PI = wp.constant(_D(pi))
_AIR = wp.constant(_D(AIR_PATH))
_SPEED = wp.constant(_D(8 * KT / pi))
_MOBILITY = wp.constant(_D(KT / (6 * pi * VISCOSITY)))
_PATH = wp.constant(_D(VAPOR_PATH))
_KELVIN = wp.constant(_D(2 * 0.035 * 0.150 / (1200 * R * 293)))
_SAT = wp.constant(_D(SATURATION))
_COEFF = wp.constant(_D(4 * pi * DIFFUSIVITY))
_EPS = wp.constant(_D(np.finfo(float).eps))
_RTOL = wp.constant(_D(1e-9))


@wp.func
def _radius(m: _Mass, b: int, i: int):
    v = m[b, i, 0] / _D(1400) + m[b, i, 1] / _D(1800) + m[b, i, 2] / _D(1200)
    return wp.cbrt(_D(0.75) * v / _PI)


@wp.kernel(enable_backward=False)
def _proposal(m: _Mass, w: _Rows, gas: _Rows, dt: _D, work: _Mass):
    b, i = wp.tid()
    film = m[b, i, 2]
    change = _D(0)
    if w[b, i] > _D(0):
        r = _radius(m, b, i)
        beta = vapor_transition_correction_wp(_PATH / r, _D(1))
        # Multiply the mole counts by 0.6 kg/mol for integral coefficients.
        activity = (
            _D(4)
            * film
            / (_D(6) * m[b, i, 0] + _D(3) * m[b, i, 1] + _D(4) * film)
        )
        surface = _SAT * activity * wp.exp(_KELVIN / r)
        change = wp.max(-film, dt * _COEFF * r * beta * (gas[b, 1] - surface))
    # Unmapped scratch lanes retain reservoirs for the substep audit.
    work[b, i, 0] = film
    work[b, i, 1] = gas[b, 1]
    work[b, i, 2] = change


@wp.kernel(enable_backward=False)
def _exchange(
    m: _Mass,
    w: _Rows,
    gas: _Rows,
    work: _Mass,
    delta: _Rows,
    gross: _Rows,
    completed: wp.array(dtype=int),
    stage: int,
):
    b = wp.tid()
    if completed[b] != stage:
        return
    uptake = _D(0)
    release = _D(0)
    for i in range(4):
        film = m[b, i, 2]
        if not (
            wp.isfinite(film) and film >= _D(0) and wp.isfinite(work[b, i, 2])
        ):
            return
        change = (film - work[b, i, 0]) * w[b, i]
        uptake += wp.max(change, _D(0))
        release += wp.max(-change, _D(0))
        work[b, i, 2] = _D(wp.inf)
    before = work[b, 0, 1]
    after = gas[b, 1]
    tol = _RTOL * (uptake + release)
    if not (
        after >= _D(0)
        and wp.isfinite(after)
        and wp.abs(delta[b, 1] * _VOL - (uptake - release)) <= tol
        and wp.abs((before - after) * _VOL - (uptake - release))
        <= tol + _EPS * _VOL * wp.max(before, after)
    ):
        return
    gross[b, 0] += uptake
    gross[b, 1] += release
    delta[b, 1] = _D(1)
    completed[b] += 1


@wp.func
def _transport(m: _Mass, b: int, i: int):
    r = _radius(m, b, i)
    d = _MOBILITY * cunningham_slip_correction_wp(_AIR / r) / r
    speed = wp.sqrt(_SPEED / (m[b, i, 0] + m[b, i, 1] + m[b, i, 2]))
    path = particle_mean_free_path_wp(d, speed)
    return wp.vec4d(r, d, g_collection_term_wp(path, r), speed)


@wp.func
def _rate(m: _Mass, b: int, i: int, j: int):
    x = _transport(m, b, i)
    y = _transport(m, b, j)
    return brownian_kernel_pair_wp(
        x[0], y[0], x[1], y[1], x[2], y[2], x[3], y[3], _D(1)
    )


@wp.kernel(enable_backward=False)
def _match(  # noqa: C901
    m: _Mass,
    w: _Rows,
    draws: _Mass,
    record: _Mass,
    h: _D,
    k: int,
    zero: int,
    completed: wp.array(dtype=int),
    stage: int,
):
    b = wp.tid()
    if completed[b] != stage:
        return
    active = wp.vec4i()
    n = int(0)
    for i in range(4):
        slot = int(draws[b, k, i])
        if w[b, slot] == _D(1):
            active[n] = slot
            n += 1
    factor = _D(n - 1 + n % 2)
    # Exhaustive admission before any acceptance, including unmatched pairs.
    selected = wp.vec2d()
    bound = _D(0)
    for i in range(n):
        for j in range(i + 1, n):
            p = factor * _rate(m, b, active[i], active[j]) / _VOL * h
            if not (p > _EPS and p <= _D(0.25)):
                return
            if zero == 1:
                p = _D(0)
            bound = wp.max(bound, p)
            if i % 2 == 0 and j == i + 1:
                selected[i // 2] = p
    record[b, k, 0] = bound
    for i in range(n // 2):
        x = active[2 * i]
        y = active[2 * i + 1]
        p = selected[i]
        record[b, k, i + 1] = p
        if draws[b, k, i + 4] < p:
            donor = wp.min(x, y)
            product = wp.max(x, y)
            for s in range(3):
                m[b, product, s] += m[b, donor, s]
                m[b, donor, s] = _D(0)
            w[b, donor] = _D(0)
    completed[b] += 1


def schedule(order, level, variant):
    """Give both operators exactly h per cycle, with explicit split calls."""
    if order not in ORDERS or level not in LEVELS or variant not in VARIANTS:
        raise ValueError("Unknown schedule")
    cycles = level * (2 if variant == "cycle" else 1)
    h = END / cycles
    calls = []
    for op in order:
        times = 2 if variant == {"G": "growth", "C": "collision"}[op] else 1
        calls.extend([(op, h / order.count(op) / times)] * times)
    for op in "CG":
        if fsum(dt for code, dt in calls if code == op) != h:
            raise ArithmeticError("Wrong exposure")
    return cycles, tuple(calls)


def tickets(prefix, ids, passes):
    """Preassign uniform slot permutations and two tickets per pass."""
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate paths")
    out = np.empty((len(ids), passes, 6))
    for row, key in zip(out, ids, strict=True):
        rng = np.random.Generator(np.random.PCG64([prefix, key]))
        row[:, :4] = rng.permuted(np.tile(np.arange(4), (passes, 1)), axis=1)
        row[:, 4:] = np.random.Generator(
            np.random.PCG64([prefix, key, 1])
        ).random((passes, 2))
    return out


def _check_draws(draws):
    n, passes, width = draws.shape
    if (
        not 1 <= n <= 128
        or passes > 512
        or width != 6
        or draws.dtype != np.float64
        or not (np.sort(draws[:, :, :4], axis=2) == np.arange(4)).all()
        or not ((draws[:, :, 4:] >= 0) & (draws[:, :, 4:] < 1)).all()
    ):
        raise ValueError("Invalid permutations or tickets")
    return n, passes


class Batch:
    """Private CUDA buffers. Discard the entire batch on any failure."""

    def __init__(self, draws):
        """Copy a validated fixed-stride stream to a new staging area."""
        n, passes = _check_draws(draws)
        self.n = n
        self.host = draws.copy()

        def upload(x):
            return wp.array(x, dtype=_D, device=DEVICE)

        def zeros(*shape):
            return wp.zeros(shape, dtype=_D, device=DEVICE)

        self.m = upload(
            np.tile(np.column_stack((UNIT * TAGS, FILM)), (n, 1, 1))
        )
        self.w = upload(np.ones((n, 4)))
        self.gas = upload(np.tile(GAS, (n, 1)))
        self.work = wp.full((n, 4, 3), np.inf, dtype=_D, device=DEVICE)
        self.delta = upload(np.ones((n, 2)))
        self.gross = zeros(n, 2)
        self.done = wp.zeros(n, dtype=int, device=DEVICE)
        self.apply = [
            self.m,
            self.work,
            self.w,
            self.gas,
            wp.array([-1, 2], dtype=wp.int32, device=DEVICE),
            upload(np.full(n, VOLUME)),
            zeros(n, 2),
            zeros(n, 2),
            zeros(n, 2),
            zeros(n, 4, 3),
            zeros(n, 4, 3),
            self.delta,
            None,
        ]
        self.draws = upload(draws) if passes else None
        self.record = zeros(n, passes, 3) if passes else None

    def growth(self, h, stage, *, zero=False):
        """Enqueue four synchronous exchanges, including the gross audits."""
        for sub in range(4):
            wp.launch(
                _proposal,
                (self.n, 4),
                [self.m, self.w, self.gas, _D(0 if zero else h / 4), self.work],
                device=DEVICE,
            )
            wp.launch(_apply, (self.n, 2), [*self.apply, sub], device=DEVICE)
            wp.launch(
                _exchange,
                self.n,
                [
                    self.m,
                    self.w,
                    self.gas,
                    self.work,
                    self.delta,
                    self.gross,
                    self.done,
                    stage + sub,
                ],
                device=DEVICE,
            )

    def collision(self, h, k, stage, *, zero=False):
        """Enqueue one disjoint matching pass, leaving the gas untouched."""
        wp.launch(
            _match,
            self.n,
            [
                self.m,
                self.w,
                self.draws,
                self.record,
                _D(h),
                k,
                int(zero),
                self.done,
                stage,
            ],
            device=DEVICE,
        )

    def finish(self, stages):
        """Synchronize and download once, after the last requested stage."""
        wp.synchronize_device(DEVICE)
        record = (
            self.record.numpy()
            if self.record is not None
            else np.empty((self.n, 0, 3))
        )
        return dict(
            mass=self.m.numpy(),
            weight=self.w.numpy(),
            gas=self.gas.numpy(),
            gross=self.gross.numpy(),
            done=self.done.numpy(),
            draws=self.host,
            record=record,
            stages=np.array(stages),
        )


def run(draws, cycles, calls):
    """Stage every cycle before admitting the full 0.24 s endpoint."""
    if (
        cycles not in (128, 256, 512)
        or cycles * sum(op == "C" for op, _ in calls) != draws.shape[1]
        or any(op not in ("G", "C") or not dt > 0 for op, dt in calls)
        or any(
            fsum(dt for code, dt in calls if code == op) != END / cycles
            for op in "CG"
        )
    ):
        raise ValueError("Wrong cycle exposure or ticket count")
    batch = Batch(draws)
    stage = k = 0
    for _ in range(cycles):
        for op, h in calls:
            if op == "G":
                batch.growth(h, stage)
                stage += 4
            else:
                batch.collision(h, k, stage)
                stage += 1
                k += 1
    result = batch.finish(stage)
    result["metrics"] = audit(**result)
    result["time_s"] = np.array(cycles * (END / cycles))
    return result


def _replay_collisions(mass, weight, draws, record):
    """Check selected ticket positions and reconstruct each surviving core."""
    n, passes = _check_draws(draws)
    if record.shape != (n, passes, 3):
        raise ArithmeticError("Wrong collision record shape")
    p = record[:, :, 1:]
    wins = draws[:, :, 4:] < p
    hits = wins.sum(axis=2)
    before = 4 - (np.cumsum(hits, axis=1) - hits)
    selected = np.arange(2) < (before // 2)[:, :, None]
    if (
        not np.isfinite(record).all()
        or not ((record >= 0) & (record <= 0.25)).all()
        or (p > record[:, :, :1]).any()
        or (p[selected] <= np.finfo(float).eps).any()
        or p[~selected].any()
        or record[:, :, 0][before < 2].any()
    ):
        raise ArithmeticError("Invalid collision probability or spare ticket")

    # Only successful passes can change the mask. Compact once per pass,
    # before either disjoint pair is applied, preserving permutation order.
    alive = np.ones((n, 4), dtype=bool)
    tags = np.tile(TAGS, (n, 1, 1))
    for b, k in zip(*np.nonzero(hits), strict=True):
        order = draws[b, k, :4].astype(int)
        slots = order[alive[b, order]]
        for pair in np.flatnonzero(wins[b, k]):
            donor, product = sorted(slots[2 * pair : 2 * pair + 2])
            alive[b, donor] = False
            tags[b, product] += tags[b, donor]
            tags[b, donor] = 0
    if not np.array_equal(weight, alive) or not np.array_equal(
        mass[:, :, :2], tags * UNIT
    ):
        raise ArithmeticError("Collision survivor or core mismatch")
    return tags


def audit(mass, weight, gas, gross, done, draws, record, stages):
    """Reject incomplete launches, lost debits and inconsistent inventories."""
    if done.shape != (len(draws),) or not (done == stages).all():
        raise ArithmeticError(f"Missing stage {done=} {stages=}")
    tags = _replay_collisions(mass, weight, draws, record)
    slots = np.concatenate((weight[:, :, None], tags, mass[:, :, 2:]), axis=2)
    values = metrics_gpu.observe(slots, gas, gross)
    tolerance = 1e-9 * gross.sum(axis=1) + 2 * np.spacing(sum(FILM))
    net = gross[:, 0] - gross[:, 1]
    if (
        np.any(abs(values[:, 4] - net) > tolerance)
        or np.any(abs(values[:, 5] - net) > tolerance)
        or np.any(
            (abs(net) > tolerance)
            & (np.sign(values[:, 4:6]) != np.sign(net[:, None])).any(axis=1)
        )
    ):
        raise ArithmeticError("Phase budget")
    return values
