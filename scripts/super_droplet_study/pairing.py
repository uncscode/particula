"""Brownian pairing coordinates only. No seed derivation or scoring."""

from scripts.super_droplet_study import protocol


def coordinates(phase, cell, replicate):
    """Describe shared and independent inputs for a future signed design."""
    if phase not in ("pilot", "score") or cell not in protocol.cells():
        raise ValueError("unknown phase or cell")
    limit = 32 if phase == "pilot" else 1024
    if type(replicate) is not int or not 0 <= replicate < limit:
        raise ValueError("invalid replicate")
    shape, members, slots, allocation = cell
    block = ("brownian-v2", phase, shape, members)
    pair = (*block, replicate)
    return {
        "population": (*pair, "population"),
        "race": (*pair, "race"),
        "thinning": (*pair, "thinning"),
        "proposal": (*pair, "proposal", slots, allocation),
        "bootstrap": (*block, "bootstrap"),
    }
