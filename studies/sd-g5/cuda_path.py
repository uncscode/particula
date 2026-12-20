"""Individual CUDA chamber paths with supplied tickets. See cuda_path.md."""

from dataclasses import dataclass, replace
from math import fsum, pi, ulp

import cuda_clock as clock
import cuda_growth as growth
import numpy as np
import warp as wp
from coupled import Frame
from cuda_growth import _D, _State
from growth import _check_phase

_UNIT_A = wp.constant(_D(1400 * (4 * pi / 3 * 1e-24)))
_UNIT_B = wp.constant(_D(1800 * (4 * pi / 3 * 1e-24)))
_FAILURE = {**clock._FAILURE, 9: "unresolved selection", 10: "invalid pair"}
_MAX_OBSERVATIONS = 16
_HEADROOM = 2 * 2**30


@wp.struct
class _Box:
    path_id: wp.int64
    time: _D
    time_low: _D
    origin_s: _D
    observed: int
    jumps: int
    a: wp.vec4i
    b: wp.vec4i
    y: _State
    inert: _D
    gross: wp.vec2d
    rounding: wp.vec2d


@wp.struct
class _Leg:
    stage: int
    status: int
    box: _Box
    horizon: _D
    duration: _D
    ticket: wp.vec4d
    stop: wp.vec4d
    hazard: _D
    end_rate: _D
    event_rate: _D
    rates: clock._Rates
    provisional: wp.vec2i
    clock_work: wp.vec2i
    growth_work: wp.vec2i
    accepted: _State
    allowance: wp.vec2d
    pair: wp.vec2i


@wp.func
def _cores(box: _Box):
    return wp.vec4d(box.a) * _UNIT_A, wp.vec4d(box.b) * _UNIT_B


@wp.kernel(enable_backward=False)
def _propose(
    k: int,
    log: wp.array2d(dtype=_Leg),
    initial: wp.array(dtype=_Box),
    times: wp.array(dtype=_D),
    law: int,
    gr: _D,
    limit: int,
    history: wp.array2d(dtype=clock._Segment),
):
    p = wp.tid()
    box = initial[p]
    if k > 0:
        prev = log[p, k - 1]
        if prev.stage != 4 or prev.status != 1:
            return
        box = prev.box
    leg = _Leg()
    leg.stage = 1
    leg.status = 1
    leg.box = box
    if box.observed < times.shape[0]:
        leg.horizon = times[box.observed]
        width, error = clock._sum_parts(leg.horizon, -box.time)
        leg.duration = width + (error - box.time_low)
        if leg.duration <= _D(0):
            leg.status = 5
            log[p, k] = leg
            return
        if box.jumps < 3:
            a, b = _cores(box)
            work = clock._segments(
                a, b, box.y, leg.duration, gr, law, limit, history, p
            )
            leg.provisional = wp.vec2i(work[0], work[1])
            leg.status = work[2]
    log[p, k] = leg


@wp.func
def _clock_budget(hazard: _D, threshold: _D, cr: _D):
    atol = clock._ATOL * cr * wp.min(_D(1), threshold)
    return _D(4) * (cr * hazard + atol)


@wp.kernel(enable_backward=False)
def _locate(
    k: int,
    log: wp.array2d(dtype=_Leg),
    history: wp.array2d(dtype=clock._Segment),
    draws: wp.array2d(dtype=wp.vec2d),
    kernel: int,
    gr: _D,
    cr: _D,
    limit: int,
    roots: int,
):
    p = wp.tid()
    leg = log[p, k]
    if leg.stage != 1 or leg.status != 1:
        return
    box = leg.box
    leg.stage = 2
    if leg.horizon > _D(0):
        if box.jumps == 3:
            leg.stop = wp.vec4d(leg.duration, _D(0), _D(0), _D(0))
        else:
            draw = draws[p, box.jumps]
            ticket = wp.vec4d(draw[0], draw[1], _D(0), _D(0))
            if k > 0:
                last = log[p, k - 1]
                # A jump resets the race, not the error in the films.
                ticket[3] = last.stop[3]
                if last.stop[1] > _D(0):
                    ticket = wp.vec4d(
                        last.stop[1], last.ticket[1], last.stop[2], last.stop[3]
                    )
            leg.ticket = ticket
            a, b = _cores(box)
            stop, trials, used, status, hazard = clock._integrate(
                a,
                b,
                history,
                p,
                leg.provisional[0],
                # All path laws are autonomous. The elapsed interval
                # preserves the signed remainder of the last absolute sum.
                _D(0),
                leg.duration,
                ticket,
                kernel,
                gr,
                cr,
                limit,
                roots,
            )
            leg.hazard = hazard
            leg.stop = stop
            leg.clock_work = wp.vec2i(trials, used)
            leg.status = status
            if status == 1 and box.origin_s > _D(0):
                # A shift of the autonomous race changes exposure at the
                # observation by its endpoint rate times the shift. Keep
                # this separate from ticket error, even across a split.
                end = history[p, leg.provisional[0] - 1].end
                rates = clock._rates(a, b, end, leg.horizon, kernel)
                rate = clock._total(rates)
                leg.end_rate = rate
                guard = stop[2] + clock._TIE * ticket[0]
                guard += _clock_budget(hazard, ticket[0], cr)
                guard += rate * box.origin_s
                if (
                    rate <= _D(0)
                    or not wp.isfinite(guard)
                    or wp.abs(ticket[0] - hazard) <= guard
                ):
                    leg.status = 7
    log[p, k] = leg


@wp.kernel(enable_backward=False)
def _accept(
    k: int,
    log: wp.array2d(dtype=_Leg),
    law: int,
    gr: _D,
    limit: int,
):
    p = wp.tid()
    leg = log[p, k]
    if leg.stage != 2 or leg.status != 1:
        return
    leg.stage = 3
    if leg.horizon > _D(0):
        a, b = _cores(leg.box)
        y, allowance, steps, attempts, status = growth._solve(
            a, b, law, leg.box.y, leg.stop[0], gr, limit
        )
        leg.accepted = y
        leg.allowance = allowance
        leg.growth_work = wp.vec2i(steps, attempts)
        leg.status = status
    log[p, k] = leg


@wp.func
def _merge(box: _Box, i: int, j: int):
    if i < 0 or i >= j or j >= 4 - box.jumps:
        return box, 10
    a = box.a
    b = box.b
    y = box.y
    a[i] += a[j]
    b[i] += b[j]
    y[i] += y[j]
    # Half a minimum spacing rounds to zero. Fusing that product into
    # an odd subnormal balance would instead round the balance up.
    spacing = growth._spacing(y[i])
    error = _D(0)
    if spacing > growth._spacing(_D(0)):
        error = _D(0.5) * spacing
    for m in range(j, 3):
        a[m] = a[m + 1]
        b[m] = b[m + 1]
        y[m] = y[m + 1]
    a[3] = 0
    b[3] = 0
    y[3] = _D(0)
    box.a = a
    box.b = b
    box.y = y
    box.rounding += wp.vec2d(error, _D(0))
    box.jumps += 1
    return box, 1


@wp.func
def _collision(
    box: _Box, ticket: wp.vec4d, stop: wp.vec4d, kernel: int, cr: _D
):
    a, b = _cores(box)
    rates = clock._rates(a, b, box.y, box.time, kernel)
    choice = clock._channel(rates, ticket, stop, kernel, cr)
    members = 4 - box.jumps
    for i in range(members - 1):
        for j in range(i + 1, members):
            if choice == clock._pair_index(i, j):
                product, status = _merge(box, i, j)
                return product, wp.vec2i(i, j), status, rates
    return box, wp.vec2i(-1, -1), 9, rates


@wp.kernel(enable_backward=False)
def _commit(k: int, log: wp.array2d(dtype=_Leg), kernel: int, cr: _D):
    p = wp.tid()
    leg = log[p, k]
    if leg.stage != 3 or leg.status != 1:
        return
    leg.stage = 4
    if leg.horizon > _D(0):
        box = leg.box
        if leg.stop[0] == leg.duration:
            box.time = leg.horizon
            box.time_low = _D(0)
        else:
            high, error = clock._sum_parts(box.time, leg.stop[0])
            time, low = clock._sum_parts(high, error + box.time_low)
            box.time = time
            box.time_low = low
        # A rounded event can still leave a short observation tail.
        # Distinct jumps must advance the reported binary64 time.
        if box.jumps < 3 and leg.stop[1] == _D(0) and box.time <= leg.box.time:
            leg.status = 5
            log[p, k] = leg
            return
        y = leg.accepted
        box.gross += wp.vec2d(y[5], y[6])
        box.rounding += leg.allowance
        y[5] = _D(0)
        y[6] = _D(0)
        box.y = y
        leg.pair = wp.vec2i(-1, -1)
        if box.jumps < 3 and leg.stop[1] == _D(0):
            box, pair, status, rates = _collision(
                box, leg.ticket, leg.stop, kernel, cr
            )
            leg.pair = pair
            leg.status = status
            leg.rates = rates
            rate = clock._total(rates)
            leg.event_rate = rate
            if status == 1 and kernel == 0 and leg.stop[3] > _D(0):
                # Only exposure through this crossing contributes to the
                # next race's origin. The provisional tail is discarded.
                z = leg.ticket[0]
                error = leg.ticket[2] + _clock_budget(z, z, cr)
                error += (clock._ROUND + clock._TIE + leg.stop[3]) * z
                box.origin_s += error / rate + growth._spacing(box.time)
                if not wp.isfinite(box.origin_s):
                    leg.status = 7
        if box.time == leg.horizon and box.time_low == _D(0):
            box.observed += 1
        leg.box = box
    log[p, k] = leg


@dataclass(frozen=True)
class Path:
    """Post-jump and observation frames with the accepted flight journal."""

    path_id: int
    frames: tuple[Frame, ...]
    flights: np.ndarray


def _require(ok, reason):
    if not ok:
        raise ArithmeticError(reason)


def _balance(start, end, bounds, gross, direction):
    for values in (end, bounds, gross):
        _require(np.isfinite(values).all() and min(values) >= 0, "reservoir")
    gain = fsum([*end[:4], *-start[:4]])
    loss = growth.VOLUME * (start[4] - end[4])
    for change, error in zip((gain, loss), bounds, strict=True):
        _check_phase(change, error, *gross, check_sign=direction)
    if not gross.any():
        _require(np.array_equal(start[:5], end[:5]), "zero flux")


def _check_exposure(leg, before, ticket, kernel, gr):
    """Check the reported debit and necessary margins without a rate solve."""
    z, _, inherited, growth_error = ticket
    _, remaining, uncertainty, allowance = leg["stop"]
    hazard = leg["hazard"]
    moving = not np.array_equal(before["y"][:4], leg["accepted"][:4])
    if moving or leg["accepted"][5:].any():
        _require(allowance == growth_error + 8 * gr, "lost growth allowance")
    if kernel == "zero":
        _require(
            hazard == 0 and remaining == z and uncertainty == inherited,
            "idle debit",
        )
        return
    _require(np.isfinite(hazard) and hazard > 0, "invalid exposure")
    gap = z - hazard
    tie = 1e-13 * z
    if remaining:
        _require(remaining < z and remaining == gap, "lost hazard debit")
        _require(gap > tie, "carry inside tie")
    elif leg["clock_work"][1]:
        _require(gap < -tie, "root without overshoot")
    else:
        _require(abs(gap) <= tie, "rootless crossing outside tie")
    relative = 64 * np.finfo(float).eps
    if kernel == "brownian":
        relative += allowance
    floor = inherited + relative * hazard
    # The device can fuse the multiply-add. Allow one rounding difference.
    _require(
        uncertainty > 0 and uncertainty >= floor - ulp(floor),
        "lost hazard uncertainty",
    )


def _check_origin(leg, before, ticket, kernel, cr, event):
    """Replay timing arithmetic from the recorded hazard and rate scales."""
    z, _, inherited, _ = ticket
    _, _, uncertainty, allowance = leg["stop"]
    origin = before["origin_s"]
    rate = leg["end_rate"]
    atol = 0.01 * cr * min(1, z)
    if origin:
        hazard = leg["hazard"]
        guard = uncertainty + 1e-13 * z + 4 * (cr * hazard + atol)
        _require(
            rate > 0 and abs(z - hazard) > guard + origin * rate,
            "unresolved origin",
        )
    else:
        _require(rate == 0, "unexpected endpoint rate")
    rate = leg["event_rate"]
    rounding = 0.0
    if event:
        _require(0 < rate < np.inf, "invalid event rate")
        if kernel == "brownian" and allowance > 0:
            error = inherited + 4 * (cr * z + atol)
            error += (64 * np.finfo(float).eps + 1e-13 + allowance) * z
            origin += error / rate + ulp(leg["box"]["time"])
            rounding = 4 * ulp(origin)
    else:
        _require(rate == 0, "unexpected event rate")
    actual = leg["box"]["origin_s"]
    _require(
        np.isfinite(actual) and abs(actual - origin) <= rounding,
        "lost origin uncertainty",
    )


def _check_time(leg, before):
    """Recover signed addition errors with independent exact summation."""
    dt = leg["stop"][0]
    start, low = before["time"], before["time_low"]
    horizon = leg["horizon"]
    width = horizon - start
    duration = width + (fsum([horizon, -start, -width]) - low)
    _require(0 < dt <= duration == leg["duration"], "invalid duration")
    if dt == duration:
        time, tail = horizon, 0.0
    else:
        high = start + dt
        correction = fsum([start, dt, -high]) + low
        time = high + correction
        tail = fsum([high, correction, -time])
    _require(
        leg["box"]["time"] == time and leg["box"]["time_low"] == tail,
        "absolute time residual",
    )
    _require(
        (time < horizon or (time == horizon and tail <= 0))
        and (
            time > start
            or (
                time == start
                and low < 0
                and dt == duration
                and (before["jumps"] == 3 or leg["stop"][1] > 0)
            )
        ),
        "time progress",
    )


def _check_clock(leg, before, ticket, limits):
    dt, remaining, uncertainty, allowance = stop = leg["stop"]
    _require(np.isfinite(stop).all(), "invalid stop")
    _check_time(leg, before)
    duration = leg["duration"]
    steps, attempts = leg["growth_work"]
    _require(0 < steps <= attempts <= limits[0], "growth counts")
    steps, attempts = leg["provisional"]
    trials, roots = leg["clock_work"]
    if before["jumps"] == 3:
        _require(
            np.isfinite(leg["box"]["origin_s"])
            and leg["box"]["origin_s"] == before["origin_s"]
            and leg["hazard"] == leg["end_rate"] == leg["event_rate"] == 0
            and not leg["rates"].any(),
            "invalid survivor clock",
        )
        _require(
            not (steps or attempts or trials or roots or leg["ticket"].any())
            and dt == duration
            and not stop[1:].any(),
            "unexpected race",
        )
        return False
    _require(
        0 < steps <= attempts <= limits[0]
        and 0 < trials <= limits[1]
        and 0 <= roots <= limits[2]
        and np.array_equal(leg["ticket"], ticket)
        and 0 <= remaining <= ticket[0]
        and uncertainty >= ticket[2]
        and allowance >= ticket[3],
        "clock or ticket",
    )
    if remaining:
        _require(
            dt == duration and not roots and remaining > uncertainty, "carry"
        )
    else:
        _require(roots or dt == duration, "missing root")
    return remaining == 0


def _check_pair(leg, before, kernel, event):
    """Replay strict selection on the six reported instantaneous rates."""
    rates = leg["rates"]
    if not event:
        _require(not rates.any(), "unexpected pair rates")
        return
    members = 4 - before["jumps"]
    active = np.array([j < members for _, j in clock._PAIRS])
    _require(
        np.isfinite(rates).all() and not rates[~active].any(),
        "invalid pair rates",
    )
    if kernel == "brownian":
        _require((rates[active] > 0).all(), "missing Brownian rate")
    else:
        constant = {
            4: [0, 0.5, 0, 0, 0.5, 0],
            3: [0.5, 0, 0, 0.5, 0, 0],
            2: [1, 0, 0, 0, 0, 0],
        }
        _require(
            kernel == "constant" and np.array_equal(rates, constant[members]),
            "invalid constant rates",
        )
    cumulative = np.cumsum(rates)
    _require(
        cumulative[-1] == leg["event_rate"]
        and (np.diff(cumulative, prepend=0)[rates > 0] > 0).all(),
        "invalid event rate",
    )
    index = np.searchsorted(
        cumulative / cumulative[-1], leg["ticket"][1], side="right"
    )
    _require(tuple(leg["pair"]) == clock._PAIRS[index], "wrong winning pair")


def _check_exchange(initial, before, leg, event, law):
    after = leg["box"]
    y = leg["accepted"].copy()
    bounds = before["rounding"] + leg["allowance"]
    gross = before["gross"] + y[5:]
    _balance(before["y"], y, leg["allowance"], y[5:], not before["gross"].any())
    _require(law != "zero" or not gross.any(), "nonzero flux")
    n = 4 - before["jumps"]
    _require(not y[n:4].any(), "inactive film")
    tags = np.stack((before["a"], before["b"]), axis=1)
    pair = None
    if event:
        i, j = pair = tuple(map(int, leg["pair"]))
        _require(0 <= i < j < n, "invalid pair")
        tags[i] += tags[j]
        y[i] += y[j]
        bounds[0] += 0.5 * ulp(y[i])
        tags[j:-1] = tags[j + 1 :]
        tags[-1] = 0
        y[j:3] = y[j + 1 : 4]
        y[3] = 0
        n -= 1
    else:
        _require((leg["pair"] == -1).all(), "unexpected pair")
    y[5:] = 0
    _require(
        after["jumps"] == 4 - n
        and np.array_equal(after["a"], tags[:, 0])
        and np.array_equal(after["b"], tags[:, 1])
        and np.array_equal(after["y"], y)
        and after["inert"] == initial["inert"]
        and np.array_equal(after["gross"], gross)
        and np.array_equal(after["rounding"], bounds),
        "merge or transfer",
    )
    # The zero-gross case already checked exact pre-jump state and replay.
    if gross.any():
        _balance(initial["y"], y, bounds, gross, True)
    return Frame(
        after["time"],
        tuple(map(tuple, tags[:n].tolist())),
        after["y"][:n].copy(),
        np.array([after["inert"], after["y"][4]]),
        *after["gross"],
        pair,
    )


def _audit(
    initial, log, times, draws, limits, law, kernel="brownian", gr=1e-8, cr=1e-8
):
    before = initial
    frames = []
    index = used = 0
    ticket = (*draws[0], 0.0, 0.0)
    for leg in log:
        _require(
            leg["status"] == 1, _FAILURE.get(leg["status"], "invalid status")
        )
        _require(leg["stage"] == 4, "missing launch")
        after = leg["box"]
        _require(after["path_id"] == initial["path_id"], "wrong path")
        if index == len(times):
            _require(leg["horizon"] == 0 and after == before, "unexpected work")
            continue
        _require(leg["horizon"] == times[index], "wrong horizon")
        event = _check_clock(leg, before, ticket, limits)
        frame = _check_exchange(initial, before, leg, event, law)
        if before["jumps"] < 3:
            _check_exposure(leg, before, ticket, kernel, gr)
            _check_origin(leg, before, ticket, kernel, cr, event)
            _check_pair(leg, before, kernel, event)
        _, remaining, uncertainty, allowance = leg["stop"]
        if event:
            frames.append(frame)
            if after["jumps"] < 3:
                ticket = (*draws[after["jumps"]], 0.0, allowance)
        elif remaining:
            ticket = (remaining, ticket[1], uncertainty, allowance)
        if frame.time_s == times[index] and after["time_low"] == 0:
            frames.append(
                replace(
                    frame,
                    pair=None,
                    film_kg=frame.film_kg.copy(),
                    gas_kg_m3=frame.gas_kg_m3.copy(),
                )
            )
            index += 1
        _require(after["observed"] == index, "observation count")
        before = after
        used += 1
    _require(index == len(times), "incomplete observations")
    return Path(int(initial["path_id"]), tuple(frames), log[:used].copy())


def _initial(ids, dry, film, gas):
    n = len(ids)
    boxes = np.zeros(n, dtype=_Box.numpy_dtype())
    boxes["path_id"] = ids
    boxes["a"] = (1, 1, 1, 1) if dry else (1, 1, 0, 0)
    boxes["b"] = 1 - boxes["a"]
    if film is None:
        film = np.full((n, 4), 0.0 if dry else 1e-21)
    if gas is None:
        gas = np.tile([1e-6, 0.0 if dry else 4e-7], (n, 1))
    if np.shape(film) != (n, 4) or np.shape(gas) != (n, 2):
        raise ValueError("Expected four films and two gases per path")
    boxes["y"][:, :4] = film
    boxes["inert"], boxes["y"][:, 4] = np.asarray(gas).T
    for values in (boxes["y"], boxes["inert"]):
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Invalid reservoir")
    return boxes


def _workspace_bytes(n):
    """Budget CUDA bytes for the full history and longest allowed schedule."""
    size = wp.types.type_size_in_bytes
    history = n * growth.MAX_ATTEMPTS * size(clock._Segment)
    uploads = n * (size(_Box) + 3 * size(wp.vec2d))
    uploads += _MAX_OBSERVATIONS * size(_D)
    journal = n * (_MAX_OBSERVATIONS + 3) * size(_Leg)
    # Allow extra copies of all transfers, 12.5% slack and 16 MiB for
    # allocation granularity. Do not count cached pool bytes as free.
    payload = history + 2 * (uploads + journal)
    return payload + (payload + 7) // 8 + 16 * 2**20


def _optimized_device(device, n):
    device = wp.get_device(device)
    if not device.is_cuda:
        raise ValueError("Optimized batches require CUDA")
    needed = _workspace_bytes(n) + _HEADROOM
    free = device.free_memory
    if type(free) is not int or free < needed:
        raise MemoryError(
            f"Need {needed} CUDA bytes including 2 GiB reserve, have {free}"
        )
    return device


def _path_ids(path_ids, algorithm_mode):
    if type(algorithm_mode) is not str or algorithm_mode not in (
        "reference",
        "optimized",
    ):
        raise ValueError("algorithm_mode must be 'reference' or 'optimized'")
    max_paths = 256 if algorithm_mode == "optimized" else 33
    ids = tuple(path_ids)
    if (
        not 1 <= len(ids) <= max_paths
        or any(type(i) is not int or not 0 <= i < 2**63 for i in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError(f"Expected 1–{max_paths} distinct path IDs")
    return ids


def _schedule(n, times, draws):
    times = np.array([growth._scalar(t) for t in times])
    if not (
        1 <= len(times) <= _MAX_OBSERVATIONS
        and np.isfinite(times).all()
        and (np.diff(times, prepend=0.0) > 0).all()
    ):
        raise ValueError("Expected 1–16 increasing positive times")
    if np.shape(draws) != (n, 3, 2):
        raise ValueError("Expected three tickets per path")
    tickets = np.array(
        [[[growth._scalar(x) for x in draw] for draw in row] for row in draws]
    )
    if (
        not np.isfinite(tickets).all()
        or (tickets[:, :, 0] <= 0).any()
        or (tickets[:, :, 1] < 0).any()
        or (tickets[:, :, 1] >= 1).any()
    ):
        raise ValueError("Invalid ticket")
    return times, tickets


def paths(
    path_ids,
    times,
    draws,
    *,
    film_kg=None,
    gas_kg_m3=None,
    dry=False,
    growth_rtol=1e-8,
    clock_rtol=1e-8,
    law="wet",
    kernel="brownian",
    max_attempts=growth.MAX_ATTEMPTS,
    max_clock=clock.MAX_CLOCK,
    max_root=clock.MAX_ROOT,
    device="cuda:0",
    algorithm_mode="reference",
):
    """Run independent four-member chambers, returning all paths or raising.

    Supply unique integer IDs, common positive observation times in seconds
    and three (threshold, uniform) pairs per ID in the same order. Optional
    films (N,4) in kg and inert/vapor gases (N,2) in kg/m³ replace defaults.
    Dry fixtures use A cores only and default to bare cores and zero vapor.
    Explicit Warp CPU is for fixture checks only.

    ``algorithm_mode="reference"`` (default) keeps the 1–33 path cap, default
    Warp launch geometry and explicit CPU fixture support.
    ``algorithm_mode="optimized"`` requires a CUDA device, checks device
    workspace before allocating and runs 1–256 paths in 32-thread blocks.
    """
    if type(dry) is not bool:
        raise ValueError("Expected a boolean dry control")
    ids = _path_ids(path_ids, algorithm_mode)
    n = len(ids)
    if algorithm_mode == "optimized":
        device = _optimized_device(device, n)
        launch = {"device": device, "block_dim": 32}
    else:
        launch = {"device": device}

    times, tickets = _schedule(n, times, draws)
    initial = _initial(ids, dry, film_kg, gas_kg_m3)
    gr, cr = map(growth._scalar, (growth_rtol, clock_rtol))
    if not (0 < gr < 1 and 0 < cr < 1):
        raise ValueError("Invalid tolerance")
    limits = (max_attempts, max_clock, max_root)
    caps = (growth.MAX_ATTEMPTS, clock.MAX_CLOCK, clock.MAX_ROOT)
    if any(
        type(x) is not int or not 1 <= x <= cap
        for x, cap in zip(limits, caps, strict=True)
    ):
        raise ValueError("Invalid work limit")
    if law not in ("wet", "zero") or kernel not in (
        "brownian",
        "constant",
        "zero",
    ):
        raise ValueError("Invalid law")
    if (
        algorithm_mode == "reference"
        and device != "cpu"
        and not wp.get_device(device).is_cuda
    ):
        raise ValueError("Expected CUDA device")
    flux, rate = growth._LAWS[law], clock._KERNELS[kernel]
    boxes = wp.array(initial, dtype=_Box, device=device)
    grid = wp.array(times, dtype=_D, device=device)
    streams = wp.array(tickets, dtype=wp.vec2d, device=device)
    history = wp.empty((n, max_attempts), dtype=clock._Segment, device=device)
    rounds = len(times) + 3
    log = wp.zeros((n, rounds), dtype=_Leg, device=device)
    for k in range(rounds):
        wp.launch(
            _propose,
            n,
            [k, log, boxes, grid, flux, gr, max_attempts, history],
            **launch,
        )
        wp.launch(
            _locate,
            n,
            [k, log, history, streams, rate, gr, cr, max_clock, max_root],
            **launch,
        )
        wp.launch(_accept, n, [k, log, flux, gr, max_attempts], **launch)
        wp.launch(_commit, n, [k, log, rate, cr], **launch)
    wp.synchronize_device(device)
    records = log.numpy()
    _require(records.shape == (n, rounds), "incomplete batch")
    results = []
    for p, path_id in enumerate(ids):
        try:
            results.append(
                _audit(
                    initial[p],
                    records[p],
                    times,
                    tickets[p],
                    limits,
                    law,
                    kernel,
                    gr,
                    cr,
                )
            )
        except ArithmeticError as exc:
            error = ArithmeticError(f"Path {path_id}: {exc}")
            error.records = records.copy()
            raise error from exc
    return tuple(results)
