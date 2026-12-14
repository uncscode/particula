"""Strict JSON and scalar checks shared by the offline recipe formats."""

import math
from decimal import Decimal, InvalidOperation

from particula.execution.archive import _json_load


def _document(recipe, kind, limit=65536):
    if not isinstance(recipe, (str, bytes)) or len(recipe) > limit:
        raise ValueError(
            f"{kind} must be JSON text of at most {limit} characters"
        )
    return _decode_json(recipe, kind)


def _decode_json(recipe, kind):
    """Decode JSON after the source document or archive has been bounded."""
    try:
        # Reject fractional controls before any binary64 conversion.
        return _json_load(recipe, parse_float=Decimal)
    except (InvalidOperation, RecursionError) as error:
        raise ValueError(
            f"{kind} JSON number or nesting out of range"
        ) from error


def _keys(value, path, required, optional=()):
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be an object")
    missing = set(required) - value.keys()
    unknown = value.keys() - set(required) - set(optional)
    if missing or unknown:
        raise ValueError(
            f"{path}: missing {sorted(missing)}, unknown {sorted(unknown)}"
        )


def _integer(value, path, maximum=1_000_000, *, minimum=1):
    # JSON Schema treats 1 and 1.0 as the same integer, but excludes true.
    if (
        type(value) not in (Decimal, int)
        or not minimum <= value <= maximum
        or int(value) != value
    ):
        raise ValueError(f"{path} must be an integer in [{minimum}, {maximum}]")
    return int(value)


def _number(value, path):
    if type(value) in (Decimal, int):
        try:
            rounded = float(value)
        except OverflowError:
            rounded = math.inf
        if math.isfinite(rounded) and (rounded != 0 or value == 0):
            return rounded
    raise ValueError(f"{path} requires a finite float64 number")
