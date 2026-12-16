"""Design and custody rules for future independent Brownian comparisons."""

from hashlib import sha256
from itertools import product
from math import ceil, isfinite

import numpy as np


def cells():
    """Enumerate physical cells before crossing each with four time levels."""
    for members in (32, 64, 128, 10000, 100000):
        small = members <= 128
        sizes = (members // 2, members) if small else (128, 512, 2048, 8192)
        for slots in sizes:
            allocations = (
                ("unit",)
                if slots == members
                else ("proportional", "tail", "skew")
            )
            for shape, rule in product(
                ("binary",) if small else ("binary", "broad"), allocations
            ):
                yield (shape, members, slots, rule)


def sample_size(pilot_sd):
    """Set a fixed cohort from 32 pilot differences in tolerance units."""
    if not isfinite(pilot_sd) or pilot_sd < 0:
        raise ValueError("invalid pilot")
    n = max(128, ceil((4 * pilot_sd / 0.5) ** 2))
    if n > 1024:
        raise ValueError("inconclusive within cohort budget")
    return n


def _digest(value):
    if len(value) != 64 or bytes.fromhex(value).hex() != value:
        raise ValueError("expected lowercase SHA-256 or 256-bit nonce")
    return value


def scoring_stream(nonce, protocol, candidate, references, cell, index, label):
    """For the independent scorer only, after signing the complete freeze."""
    if cell not in cells() or index not in range(1024):
        raise ValueError("unknown scoring unit")
    if label not in ("population", "proposal", "race", "thinning", "bootstrap"):
        raise ValueError("unknown stream")
    fields = (
        "brownian-v1",
        _digest(nonce),
        _digest(protocol),
        _digest(candidate),
        _digest(references),
        *map(str, cell),
        str(index),
        label,
    )
    seed = int.from_bytes(
        sha256("|".join(fields).encode("ascii")).digest(), "big"
    )
    return np.random.Generator(np.random.PCG64(seed))
