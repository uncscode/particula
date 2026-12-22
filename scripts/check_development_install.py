"""Probe a preview from its isolated smoke environment with python -I."""

import hashlib
import json
import sys
from importlib.metadata import distribution
from pathlib import Path


def check(wheel: Path, expected: str) -> None:
    """Require the exact local archive and both citation identities."""
    import particula
    from particula.execution.cpu_simulation import CPUSimulation
    from particula.execution.tests.cpu_citations_test import scenario

    installed = distribution("particula")
    source = json.loads(installed.read_text("direct_url.json") or "{}")
    with wheel.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if (
        source["url"] != wheel.as_uri()
        or source["archive_info"]["hashes"]["sha256"] != digest
        or not Path(particula.__file__).resolve().is_relative_to(sys.prefix)
        or installed.version != expected
        or particula.__version__ != expected
    ):
        raise ValueError("Wrong installed development wheel")

    state, process, dt = scenario("coagulation")
    owner = CPUSimulation(
        state, process, time_step=dt, root_seed=35, capture_citations=True
    )
    configured = owner.cite().data()
    owner.step(dt)
    (observed,) = owner.cite(mode="observed").snapshots()
    if (
        configured["version"] != expected
        or observed.data()["version"] != expected
        or not configured["works"]
        or "particula" not in observed.data()["observed"]
    ):
        raise ValueError("Unexpected installed citation evidence")
    print(f"Verified wheel and both citation modes for {expected}")


if __name__ == "__main__":
    check(Path(sys.argv[1]), sys.argv[2])
