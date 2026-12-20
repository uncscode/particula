"""Time the candidate NPZ round trip, also usable without Warp or a GPU."""

import hashlib
import json
import sys
from io import BytesIO
from pathlib import Path
from time import perf_counter_ns as clock

import numpy as np

# First excluded batch and a 512-pass fit from the closed refusal.
SOURCES = {
    "074": "7ec6830e697181c0631443e544a33ecbaa4709c4555ddba8a3516246c3987aba",
    "009": "0d21f38d9073b7d6aec765179fd6cb149d83b9e85648750440ce645817116f79",
}


def archive(path, data):
    """Keep both member loads per field from the original archive check."""
    start = clock()
    with path.open("xb") as file:
        np.savez(file, **data)
    written = clock()
    raw = path.read_bytes()
    read = clock()
    digest = hashlib.sha256(raw).hexdigest()
    hashed = clock()
    del raw
    compared = 0
    with np.load(path, allow_pickle=False) as check:
        begin = clock()
        if check.files != list(data):
            raise ArithmeticError("Archive fields changed")
        compared += clock() - begin
        for key, value in data.items():
            member = check[key]
            begin = clock()
            if not np.array_equal(member, value):
                raise ArithmeticError(f"Archive value changed in {key}")
            compared += clock() - begin
            del member
            dtype = check[key].dtype
            begin = clock()
            if dtype != value.dtype:
                raise ArithmeticError(f"Archive dtype changed in {key}")
            compared += clock() - begin
    end = clock()
    return digest, dict(
        write=written - start,
        read=read - written,
        digest=hashed - read,
        decode=end - hashed - compared,
        compare=compared,
    )


def isolate(source, output):
    """Preload verified arrays and time twelve alternating pairs of copies."""
    output.mkdir()
    payloads = {}
    for name, expected in SOURCES.items():
        raw = (source / f"{name}.npz").read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Changed input {name}")
        with np.load(BytesIO(raw), allow_pickle=False) as data:
            payloads[name] = dict(data)
    with (output / "ledger.jsonl").open("x") as stream:
        for rep in range(12):
            for name, data in payloads.items():
                path = output / f"{rep:02}-{name}.npz"
                digest, ns = archive(path, data)
                row = dict(source=name, rep=rep, sha256=digest, ns=ns)
                print(json.dumps(row), file=stream, flush=True)


if __name__ == "__main__":
    isolate(Path(sys.argv[1]), Path(sys.argv[2]))
