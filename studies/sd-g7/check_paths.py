"""Check per-pass equality and compare uninstrumented warm window costs."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import replay
from inspect_cost import ARMS, path, setup
from replay import window


def checkpoint(current):
    """Check totals and hash common state independently of cache layout."""
    state = current.snapshot()
    actual = window.sd._preflight(state, False, None)
    if hasattr(current, "totals"):
        saved = current.totals.inventory()
        if (
            saved.members != actual.members
            or not np.array_equal(saved.species, actual.species)
            or saved.volume != actual.volume
            or saved.charge != actual.charge
        ):
            raise ArithmeticError("saved inventory differs from snapshot")
    metadata = (
        current.identity,
        current.backend,
        current.box_id,
        current.weight,
        current.passes,
        current.completed,
        current.stream.hex(),
        replay.payload(state),
    )
    return json.dumps(metadata).encode()


def fingerprint(backend, w, passes, index):
    """Hash all checkpoints and diagnostics, including alignment and holes."""
    current = replay.initial(backend, w, passes, index)
    summary = hashlib.sha256(checkpoint(current))
    for _ in range(passes):
        (result,) = window._advance((current,))
        current = result.window
        summary.update(checkpoint(current))
        summary.update(np.float64(result.bound).tobytes())
        summary.update(
            replay.digest(result.pairs, result.tickets, result.data).encode()
        )
    return summary.hexdigest()


def run(order, output):
    """Run a block in either the archived or the candidate package root."""
    setup()
    ids = (1026, 1027) if order == 0 else (1028, 1029)
    evidence = []
    for backend in ("cuda:0", "numpy"):
        for w, passes in ARMS:
            checks = [
                fingerprint(backend, w, passes, index)
                for index in (1024, 1025, *ids)
            ]
            for index in ids:
                start = perf_counter()
                path(backend, w, passes, index)
                elapsed = perf_counter() - start
                evidence.append(
                    dict(
                        backend=backend,
                        weight=w,
                        passes=passes,
                        index=index,
                        seconds=elapsed,
                        checks=checks,
                    )
                )
    with output.open("x") as stream:
        json.dump(evidence, stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("order", type=int, choices=[0, 1])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.order, args.output)
