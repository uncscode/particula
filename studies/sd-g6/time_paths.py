"""One foreground worker for the dry timing protocol. Use cost.py to run."""

import hashlib
import json
import resource
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
G2 = ROOT / "studies/sd-g2"
N = 8192
VOLUME = N / 1e13
ARMS = [("individual", 0, 0)] + [
    (method, w, p)
    for w in (1, 2, 4)
    for p in (32, 64)
    for method in ("numpy", "cuda:0")
]


def schedule(mode):
    """Yield exactly one startup or the complete balanced warm sequence."""
    if mode == "warm":
        for index in (1098, *range(1100, 1106)):
            for arm in reversed(ARMS) if index % 2 else ARMS:
                yield index, *arm
    else:
        yield 1099, *next(arm for arm in ARMS if arm[0] == mode)


class Tickets:
    """Count one channel ticket per direct event, excluding waiting times."""

    def __init__(self, rng):
        """Forward waiting times unchanged and start with no events."""
        self.rng = rng
        self.exponential = rng.exponential
        self.events = 0

    def random(self):
        """Record a selection without changing the generator sequence."""
        self.events += 1
        return self.rng.random()


def individual(index):
    """Run the unmodified G2 direct method with independent debit checks."""
    import finite_box as box
    import numpy as np
    from observables import individual as observe

    rng = Tickets(np.random.default_rng([0x47324201, 2, 0, 0, index]))
    states = box.simulate(
        {box.A: N // 2, box.B: N // 2}, 8, VOLUME, (20.0, 40.0), rng
    )
    if any(box.inventory(s) != (4096, 4096) for s in states):
        raise ArithmeticError("lost material")
    values = [observe(s, 8) for s in states]
    return values, rng.events, rng.events, None


def fresh(weight):
    """Build the alternating particle-resolved input in SI units."""
    import numpy as np
    from particula.particles.particle_data import ParticleData

    count = N // weight
    mass = 4 * np.pi / 3 * 1400 * (10e-9) ** 3
    masses = np.zeros((1, count, 2))
    masses[0, ::2, 0] = mass
    masses[0, 1::2, 1] = 8 * mass
    return ParticleData(
        population=np.full((1, count), float(weight)),
        masses=masses,
        charge=np.zeros((1, count)),
        density=np.full(2, 1400.0),
        volume=np.array([VOLUME]),
        distribution_type="particle_resolved",
    ), mass


def seal(digest, *fields):
    """Frame bytes to compare continuation without backend-specific rates."""
    for field in fields:
        digest.update(len(field).to_bytes(8, "little"))
        digest.update(field)


def window(index, method, weight, passes):
    """Check every ordered step and reduce both clocks within the timer."""
    import numpy as np
    from observables import grouped
    from particula.dynamics.coagulation.particle_resolved_step import (
        _brownian_window as model,
    )

    state, mass = fresh(weight)
    current = model._start(
        state,
        box_id=index,
        backend=method,
        sampler="pcg64",
        time_step=40.0 / passes,
        temperature=293.0,
        pressure=101325.0,
    )
    digest = hashlib.sha256()
    seal(digest, current.counts, current.masses, current.stream)
    values = []
    events = loss = 0
    for step in range(1, passes + 1):
        (result,) = model._advance((current,))
        current = result.window
        if current.time != step * (40.0 / passes) or current.box_id != index:
            raise ArithmeticError("incorrect continuation")
        transfer = result.data[:, 2]
        loss += int(transfer.sum())
        events += int(np.count_nonzero(transfer))
        seal(
            digest,
            current.counts,
            current.masses,
            current.stream,
            np.float64(current.time).tobytes(),
            result.pairs.tobytes(),
            result.tickets.tobytes(),
            transfer.tobytes(),
        )
        if step in (passes // 2, passes):
            snapshot = current.snapshot()
            values.append(grouped(snapshot, mass, 8))
            if values[-1][0] != N - loss:
                raise ArithmeticError("incorrect count debit")
    if method == "cuda:0":
        import warp as wp

        wp.synchronize_device("cuda:0")
    final = model.sd._preflight(snapshot, False, None)
    expected = np.array([4096 * mass, 4096 * 8 * mass])
    if (
        final.members != N - loss
        or not np.allclose(final.species, expected, rtol=2e-12, atol=0)
        or not np.isclose(
            final.volume, expected.sum() / 1400, rtol=2e-12, atol=0
        )
    ):
        raise ArithmeticError("invalid final inventory")
    return values, events, loss, digest.hexdigest()


def measure(index, method, weight, passes):
    """Time a single full path, excluding reporting and between-run checks."""
    import numpy as np

    start = perf_counter()
    values, events, loss, trajectory = (
        individual(index)
        if method == "individual"
        else window(index, method, weight, passes)
    )
    obs = np.asarray(values)
    if (
        obs.shape != (2, 30)
        or not np.isfinite(obs).all()
        or events < 10
        or loss < 0.01 * N
        or N - obs[-1, 0] != loss
    ):
        raise ArithmeticError("incomplete or inactive path")
    observations = hashlib.sha256(obs.tobytes()).hexdigest()
    elapsed = perf_counter() - start
    return dict(
        index=index,
        method=method,
        weight=weight,
        passes=passes,
        seconds=elapsed,
        events=events,
        loss=loss,
        trajectory=trajectory,
        observations=observations,
    )


def initialize(mode):
    """Load only needed dependencies and require the recorded runtime."""
    start = perf_counter()
    import numpy as np
    import observables

    if mode in ("individual", "warm"):
        import finite_box
    if mode != "individual":
        import particula
        from particula.dynamics.coagulation.particle_resolved_step import (
            _brownian_window as model,
        )
    if mode in ("cuda:0", "warm"):
        import warp as wp
        from particula.gpu.kernels import _super_droplet_window as cuda

    loaded = perf_counter()
    if (
        sys.version_info[:3] != (3, 12, 12)
        or np.__version__ != "2.3.4"
        or Path(observables.__file__).resolve() != G2 / "observables.py"
    ):
        raise RuntimeError("wrong runtime or observation source")
    if mode in ("individual", "warm") and (
        Path(finite_box.__file__).resolve() != G2 / "finite_box.py"
        or finite_box.kernel.cache_info().currsize
        or finite_box.transport.cache_info().currsize
    ):
        raise RuntimeError("unexpected reference or cache")
    if mode != "individual":
        if Path(particula.__file__).resolve() != ROOT / "particula/__init__.py":
            raise RuntimeError("unexpected package")
        model._runtime("numpy")
    details = dict(mode=mode, numpy=np.__version__, imports_s=loaded - start)
    if mode in ("cuda:0", "warm"):
        wp.init()
        gpu = cuda._device()
        wp.set_mempool_enabled(gpu, False)
        free = gpu.free_memory
        if 514 * 2**20 >= min(4 * 2**30, free // 2):
            raise MemoryError("insufficient device reserve")
        details.update(warp=wp.__version__, gpu=gpu.name, free_bytes=free)
    details["init_s"] = perf_counter() - loaded
    return details


def worker(mode, output):
    """Flush completed paths even when the next path fails."""
    with output.open("x") as stream:

        def emit(record):
            print(json.dumps(record, allow_nan=False), file=stream, flush=True)

        emit(initialize(mode))
        previous = None
        for key in schedule(mode):
            row = measure(*key)
            emit(row)
            if mode == "warm" and key[1] in ("cuda:0", "numpy"):
                # The opposite backend runs immediately adjacent in warm mode.
                if previous is None:
                    previous = row
                else:
                    check_pair(previous, row)
                    previous = None
        emit(
            dict(
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            )
        )


def check_pair(left, right):
    """Compare all measured fields except elapsed time and backend name."""
    if {left["method"], right["method"]} != {"numpy", "cuda:0"} or any(
        left[k] != right[k] for k in left if k not in ("seconds", "method")
    ):
        raise ArithmeticError("window disagreement")


if __name__ == "__main__":
    worker(sys.argv[1], Path(sys.argv[2]))
