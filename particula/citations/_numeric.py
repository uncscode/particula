"""Native numeric operand checks for observed method evidence."""

import numpy as np

_REAL_SCALARS = frozenset(
    np.dtype(code).type
    for code in np.typecodes["AllInteger"] + np.typecodes["Float"]
)


def native_real(value):
    """Recognize ordinary real operands without invoking numeric overloads."""
    cls = type(value)
    if cls is np.ndarray:
        return value.dtype.kind in "fibu"
    # A custom scalar metaclass can override hashing and equality.
    return (
        cls is float
        or cls is int
        or (type(cls) is type and cls in _REAL_SCALARS)
    )
