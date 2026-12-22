"""Order supported Particula identities without normalizing stored versions."""

import re
from datetime import date


def _parts(value: str) -> tuple[int, ...]:
    if not re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", value):
        raise ValueError(f"Invalid version: {value}")
    return tuple(map(int, value.split(".")))


def release_key(value: str) -> tuple[int, ...]:
    """Accept only canonical stable releases as catalog bounds."""
    return (*_parts(value), 1)


def runtime_key(value: str) -> tuple[int, ...]:
    """Order dated builds before their final release, as in PEP 440."""
    if not isinstance(value, str):
        raise ValueError("Expected a Particula version string")
    base, separator, day = value.partition(".dev")
    if not separator:
        return release_key(value)
    parts = _parts(base)
    # The planner targets the next minor at patch zero. Years below 1000
    # would lose a leading zero when normalized as a development number.
    if parts[1] == 0 or parts[2] != 0 or not re.fullmatch("[1-9][0-9]{7}", day):
        raise ValueError(f"Invalid development version: {value}")
    date.fromisoformat(day)
    return (*parts, 0, int(day))
