"""Validate the recorded pilot frames, without replaying the solvers."""

import json
from dataclasses import fields
from math import fsum, isfinite, ulp
from pathlib import Path

from coupled import Frame
from growth import _check_phase
from pilot import FILM, GAS, IDS, LEVELS, TAGS, VOLUME, observe

FRAME_KEYS = {field.name for field in fields(Frame)}


def _number(value):
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError("Expected a finite nonnegative quantity")
    return value


def _object(items):
    record = dict(items)
    if len(record) != len(items) or "failure" in record:
        raise ValueError("Duplicate field or failed attempt")
    return record


def _record(lines, fields):
    record = json.loads(next(lines, "{}"), object_pairs_hook=_object)
    if not isinstance(record, dict) or record.keys() != fields:
        raise ValueError("Missing or unexpected journal fields")
    return record


def _merge(tags, film, pair):
    if (
        not isinstance(pair, list)
        or len(pair) != 2
        or any(type(i) is not int for i in pair)
        or not 0 <= pair[0] < pair[1] < len(tags)
    ):
        raise ValueError("Invalid pair")
    i, j = pair
    tags[i] = [a + b for a, b in zip(tags[i], tags.pop(j), strict=True)]
    film[i] += film.pop(j)


def _reservoirs(frame, tags):
    if (
        frame.tags != tags
        or any(type(n) is not int for tag in frame.tags for n in tag)
        or not isinstance(frame.film_kg, list)
        or len(frame.film_kg) != len(tags)
        or not isinstance(frame.gas_kg_m3, list)
        or len(frame.gas_kg_m3) != 2
        or frame.gas_kg_m3[0] != GAS[0]
    ):
        raise ValueError("Invalid tags, count or reservoirs")
    for value in (
        *frame.film_kg,
        *frame.gas_kg_m3,
        frame.uptake_kg,
        frame.release_kg,
    ):
        _number(value)


def _balance(frame, film, rounding):
    # Only the merge rounding can be recovered. Apply the reference gross
    # tolerance without adding an unknown solver-step rounding allowance.
    u, e = frame.uptake_kg, frame.release_kg
    if u == e == 0 and (frame.gas_kg_m3 != list(GAS) or frame.film_kg != film):
        raise ValueError("Zero exchange changed reservoirs")
    gain = fsum(frame.film_kg + [-m for m in FILM])
    loss = VOLUME * (GAS[1] - frame.gas_kg_m3[1])
    try:
        _check_phase(gain, rounding, u, e)
        _check_phase(loss, 0, u, e)
    except ArithmeticError as error:
        raise ValueError("Invalid recorded phase budget") from error


def _frame(raw, previous, next_time):
    if not isinstance(raw, dict) or raw.keys() != FRAME_KEYS:
        raise ValueError("Invalid frame fields")
    frame = Frame(**raw)
    time = _number(frame.time_s)
    last = previous["time_s"] if previous else 0
    if next_time is None or not last <= time <= next_time:
        raise ValueError("Frame out of order")
    if time == last:
        if (
            not previous
            or frame.pair is not None
            or raw != dict(previous, pair=None)
        ):
            raise ValueError("Expected the observation of a tied jump")
    return frame


def _check_frames(frames, times, control):
    """Replay tag debits and, until first exchange, exact film additions."""
    tags = [list(tag) for tag in TAGS]
    film = list(FILM)
    uptake = release = rounding = 0
    clocks = iter(times)
    next_time = next(clocks)
    if not isinstance(frames, list) or not frames:
        raise ValueError("Missing frames")
    previous = None
    for raw in frames:
        frame = _frame(raw, previous, next_time)
        if frame.pair is None:
            if frame.time_s != next_time:
                raise ValueError("Wrong observation grid")
            next_time = next(clocks, None)
        else:
            if control:
                raise ValueError("Unexpected jump")
            _merge(tags, film, frame.pair)
        _reservoirs(frame, tags)
        if frame.uptake_kg < uptake or frame.release_kg < release:
            raise ValueError("Decreasing gross transfer")
        if frame.pair is not None:
            rounding += 0.5 * ulp(frame.film_kg[frame.pair[0]])
        _balance(frame, film, rounding)
        uptake, release = frame.uptake_kg, frame.release_kg
        previous = raw
    if next_time is not None:
        raise ValueError("Missing observation")
    return observe(frame)


def _read_run(lines, path_id, level, earliest):
    key = {"path_id", "level"}
    attempt = _record(lines, key | {"attempt_s"})
    result = _record(lines, key | {"seconds", "frames", "metrics"})
    for row in (attempt, result):
        if (
            type(row["path_id"]) is not type(path_id)
            or row["path_id"] != path_id
            or row["level"] != level
        ):
            raise ValueError("Missing or unexpected path")
    start = _number(attempt["attempt_s"])
    duration = _number(result["seconds"])
    if not earliest <= start < 1500 or duration <= 0:
        raise ValueError("Invalid attempt or duration")
    expected = _check_frames(
        result["frames"], LEVELS[level][2], path_id is None
    )
    metrics = result["metrics"]
    if metrics != expected or any(
        type(v) not in (int, float) or not isfinite(v) for v in metrics.values()
    ):
        raise ValueError("Invalid terminal observations")
    return result, start, start + duration


def _zero_budget(records):
    """A zero-gross baseline requires exact zero exchange at every level."""

    def transferred(row):
        metrics = row["metrics"]
        return metrics["uptake"] != 0 or metrics["release"] != 0

    if not any(map(transferred, records["base"][1:])):
        if any(transferred(row) for rows in records.values() for row in rows):
            raise ValueError("Expected zero gross transfer at all levels")


def read_pilot(path):
    """Require the exact attempt sequence, one result each and completion."""
    lines = iter(Path(path).read_text(encoding="utf-8").splitlines())
    records = {name: [] for name in LEVELS}
    earliest = 0
    for path_id in (None, *IDS):
        for name in LEVELS:
            result, start, earliest = _read_run(lines, path_id, name, earliest)
            if name == "base":
                path_start = start
            records[name].append(result)
        if path_id == IDS[0] and earliest - path_start > 40:
            raise ValueError("First path exceeded cutoff")
    end = _record(lines, {"completed_s"})
    if (
        not earliest <= _number(end["completed_s"]) <= 1800
        or next(lines, None) is not None
    ):
        raise ValueError("Expected exactly one complete pilot")
    _zero_budget(records)
    return records
