"""Native CPU/adaptive disk restart with data records and caller physics."""

from dataclasses import dataclass, replace

import numpy as np

from particula import __version__, _cpu_batch
from particula.execution.archive import read_archive, write_archive
from particula.execution.checkpoint_io import _decode, _Encoder, _types
from particula.execution.condensation_ode import CondensationODE
from particula.execution.cpu_configuration import condensation_identity
from particula.execution.cpu_simulation import (
    CPUCheckpoint,
    _BulkMoments,
    pack_native,
    unpack_native,
)
from particula.execution.forcing import EnvironmentForcing, checkpoint_forcing
from particula.execution.ode import AdaptiveSolver, StepStatistics
from particula.execution.split_restart import SplitCheckpoint


@dataclass(frozen=True)
class CondensationCheckpoint:
    """Keep scaled state, controller history and native configuration.

    Schemas 5 (native) and 6 (statistical) retain the algorithm mode and
    the accepted RK23 derivative. Statistical bases also store the template
    and binding time in seconds. Earlier schemas 3 and 4 use reference rates.
    """

    schema_version: int
    base: tuple
    configuration: object
    state: np.ndarray
    scale: np.ndarray
    time: float
    method: str
    rtol: np.ndarray
    atol: np.ndarray
    next_step: float
    min_step: float
    max_step: float
    max_trials: int
    last_error: float | None
    statistics: StepStatistics
    viscosity: np.ndarray | None
    forcing: EnvironmentForcing | None
    algorithm_mode: str = "reference"
    fsal_k1: np.ndarray | None = None


def checkpoint_condensation(owner):
    """Capture adaptive state without advancing or resetting its controller."""
    if type(owner) is not CondensationODE:
        raise TypeError("requires CondensationODE")
    forcing = checkpoint_forcing(owner._forcing)
    solver = owner.solver
    plan = condensation_identity(
        owner._strategy, dynamic_viscosity=owner._viscosity
    )
    base = pack_native(owner._base)
    version = 5
    if owner._statistical_layout is not None:
        # Keep the original scale and layout origin across repeated resumes.
        base = (base, owner._statistical_layout.to_bytes(), owner._layout_time)
        version = 6
    return CondensationCheckpoint(
        version,
        base,
        plan,
        solver.state,
        owner._scale.copy(),
        solver.time,
        solver.method,
        solver.rtol.copy(),
        solver.atol.copy(),
        solver.next_step,
        solver.min_step,
        solver.max_step,
        solver.max_trials,
        solver.last_error,
        replace(solver.statistics),
        None if owner._viscosity is None else owner._viscosity.copy(),
        forcing,
        owner.algorithm_mode,
        None if solver._fsal_k1 is None else solver._fsal_k1.copy(),
    )


def _restore_rk23_derivative(solver, saved):
    """Restore the derivative at the accepted state without a new rate call."""
    cached = saved.fsal_k1
    if cached is not None:
        if (
            not solver._fsal
            or saved.method != "rk23"
            or type(cached) is not np.ndarray
            or cached.dtype != np.float64
            or cached.shape != saved.scale.shape
            or not np.all(np.isfinite(cached))
        ):
            raise ValueError(
                "invalid RK23 derivative in condensation checkpoint"
            )
        solver._fsal_k1 = cached.copy()
    elif solver._fsal and saved.method == "rk23" and saved.statistics.accepted:
        raise ValueError("missing RK23 derivative in condensation checkpoint")


def resume_condensation(saved, strategy):
    """Restore the same scaled coordinates and adaptive continuation policy."""
    if (
        type(saved) is not CondensationCheckpoint
        or type(saved.schema_version) is not int
        or saved.schema_version not in (3, 4, 5, 6)
    ):
        raise ValueError("unsupported adaptive condensation checkpoint")
    plan = condensation_identity(strategy, dynamic_viscosity=saved.viscosity)
    if plan != saved.configuration:
        raise ValueError("condensation physics differs from checkpoint")
    initial_time = AdaptiveSolver._scalar(saved.time, "time", positive=False)
    options = {}
    if saved.schema_version in (3, 4) and (
        saved.algorithm_mode != "reference" or saved.fsal_k1 is not None
    ):
        raise ValueError(
            "legacy condensation checkpoints require reference mode"
        )
    if saved.schema_version in (4, 6):
        from particula.dynamics.condensation.statistical_condensation import (
            StatisticalCondensationLayout,
        )

        if type(saved.base) is not tuple or len(saved.base) != 3:
            raise ValueError("invalid adaptive statistical checkpoint base")
        native_base, template, initial_time = saved.base
        if (
            type(initial_time) is not float
            or not np.isfinite(initial_time)
            or not 0 <= initial_time <= saved.time
            or type(template) is not bytes
        ):
            raise ValueError("invalid statistical layout origin or template")
        base = unpack_native(native_base)
        layout = StatisticalCondensationLayout.from_bytes(
            template, base.particles, require_initial=True
        )
        base.particles = layout.template
        options = dict(
            statistical_water_index=layout.water_index,
            statistical_flank_intervals=layout.flank_intervals,
        )
    else:
        base = unpack_native(saved.base)
    owner = CondensationODE(
        base,
        strategy,
        dynamic_viscosity=saved.viscosity,
        forcing=checkpoint_forcing(saved.forcing),
        time=initial_time,
        method=saved.method,
        algorithm_mode=saved.algorithm_mode,
        **options,
    )
    if np.shape(saved.state) != owner._scale.shape or not np.array_equal(
        saved.scale, owner._scale
    ):
        raise ValueError("adaptive coordinates differ from checkpoint")
    if saved.last_error is not None and (
        not np.isfinite(saved.last_error) or not 0 <= saved.last_error <= 1
    ):
        raise ValueError("invalid accepted error estimate")
    if type(saved.statistics) is not StepStatistics or any(
        type(value) is not int or value < 0
        for value in vars(saved.statistics).values()
    ):
        raise ValueError("invalid adaptive work counters")
    owner.solver = AdaptiveSolver(
        owner.problem,
        saved.state,
        time=saved.time,
        method=saved.method,
        rtol=saved.rtol,
        atol=saved.atol,
        first_step=saved.next_step,
        min_step=saved.min_step,
        max_step=saved.max_step,
        max_trials=saved.max_trials,
        fsal=owner.solver._fsal,
    )
    _restore_rk23_derivative(owner.solver, saved)
    owner.solver.last_error = saved.last_error
    owner.solver.statistics = replace(saved.statistics)
    return owner


def _validate_bulk_record(checkpoint, arrays):
    """Keep the ordered bulk payload exclusive to fixed-step schema 4."""
    if type(checkpoint) is not CPUCheckpoint:
        return
    state = checkpoint.state
    if checkpoint.schema_version != 4:
        if (
            isinstance(state, tuple)
            and state
            and type(state[0]) is _BulkMoments
        ):
            raise ValueError("bulk state requires CPU checkpoint schema 4")
        return
    if type(checkpoint.schema_version) is not int:
        raise ValueError("invalid bulk CPU checkpoint version")
    restored = unpack_native(state, bulk=True)
    # Schema 4 stores exactly one array per native or extension lane.
    # Process identity and random continuation use primitives and bytes.
    if len(arrays) != len(_cpu_batch.arrays(restored)):
        raise ValueError("bulk CPU checkpoint array inventory differs")


def save_cpu_checkpoint(checkpoint, path, *, compressed=True):
    """Atomically save supported native CPU or adaptive controller data only."""
    if type(checkpoint) not in (
        CPUCheckpoint,
        CondensationCheckpoint,
        SplitCheckpoint,
    ):
        raise TypeError("unsupported native CPU checkpoint")
    encoder = _Encoder(cpu_only=True)
    tree = encoder.encode(checkpoint)
    _validate_bulk_record(checkpoint, encoder.arrays)
    metadata = {
        "schema": "particula-cpu-restart",
        "version": 1,
        "package_version": __version__,
        "numpy_version": np.__version__,
        "checkpoint": tree,
    }
    write_archive(
        path,
        kind="restart",
        metadata=metadata,
        arrays=encoder.arrays,
        blobs=encoder.blobs,
        compressed=compressed,
    )


def load_cpu_checkpoint(path, *, max_bytes=512 * 1024 * 1024):
    """Read CPU restart data; resume separately with matching physics."""
    metadata, arrays, blobs = read_archive(
        path, kind="restart", max_bytes=max_bytes
    )
    try:
        if metadata["schema"] in (
            "particula-prepared-restart",
            "particula-adaptive-gpu-restart",
            "particula-coupled-gpu-restart",
        ):
            raise ValueError(
                "Prepared and GPU checkpoints require Warp and their loader. "
                "They cannot resume as native CPU state."
            )
        if (
            metadata["schema"] != "particula-cpu-restart"
            or type(metadata["version"]) is not int
            or metadata["version"] != 1
            or metadata["package_version"] != __version__
            or metadata["numpy_version"] != np.__version__
        ):
            raise ValueError(
                "CPU restart requires matching schema/package/runtime"
            )
        records, enums = _types(cpu_only=True)
        saved = _decode(metadata["checkpoint"], arrays, blobs, records, enums)
        if type(saved) not in (
            CPUCheckpoint,
            CondensationCheckpoint,
            SplitCheckpoint,
        ):
            raise ValueError("unsupported CPU restart record")
        _validate_bulk_record(saved, arrays)
        return saved
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError("malformed CPU restart record") from error
