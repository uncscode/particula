"""Versioned statistical particle observations and CPU continuation files."""

import json
import os
from dataclasses import fields
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from particula.particles.statistical_particle_data import (
    StatisticalParticleBox,
    StatisticalParticleData,
)


def _pack_statistical_state(data):
    """Flatten a validated population for disk storage or device transfer.

    Args:
        data: Native statistical population on CPU.

    Returns:
        Schema header and named numeric arrays, including buffer and RNG state.
        Array entries may share storage with the input.

    Raises:
        ValueError: The statistical population fails validation.
    """
    data.validate_representation()
    header = dict(
        version=1,
        species=list(data.species),
        capacity=int(data.capacity),
        buffer_capacity=int(data.buffer_capacity),
        boxes=data.n_boxes,
        box_ids=list(data.box_ids),
    )
    arrays = {"volume": data.volume}
    for i, b in enumerate(data.boxes):
        for key, value in b.packet.items():
            arrays[f"{i}.packet.{key}"] = value
        for field in fields(b):
            if field.name != "packet":
                arrays[f"{i}.{field.name}"] = np.asarray(getattr(b, field.name))
    return header, arrays


def _unpack_statistical_state(header, arrays):
    """Rebuild a validated CPU population from the versioned array layout.

    Args:
        header: Archive metadata with version, ordered dry species, box IDs and
            capacities.
        arrays: Named numeric fields produced by packing the population.

    Returns:
        Statistical particle population with detached packet and continuation
        arrays.

    Raises:
        KeyError: A required header field or numeric array is missing.
        ValueError: The schema version, dimensions, array names or restored
            state are invalid.
    """
    if header.get("version") != 1:
        raise ValueError("unsupported statistical particle schema")
    boxes = []
    remaining = dict(arrays)
    volume = remaining.pop("volume").copy()
    if header["boxes"] != len(volume):
        raise ValueError("invalid box count")
    for i in range(len(volume)):
        prefix = f"{i}.packet."
        packet = {
            k[len(prefix) :]: remaining.pop(k).copy()
            for k in list(remaining)
            if k.startswith(prefix)
        }
        state = {
            f.name: remaining.pop(f"{i}.{f.name}").copy()
            for f in fields(StatisticalParticleBox)
            if f.name != "packet"
        }
        for key in ("clock", "window", "diameter_gain"):
            if state[key].shape != ():
                raise ValueError(f"invalid scalar {key}")
            state[key] = float(state[key])
        boxes.append(StatisticalParticleBox(packet=packet, **state))
    if remaining:
        raise ValueError("unrecognized statistical checkpoint arrays")
    return StatisticalParticleData(
        tuple(boxes),
        tuple(header["species"]),
        volume,
        header["capacity"],
        header["buffer_capacity"],
        tuple(header["box_ids"]),
    )


# Original concrete-module entry points for in-memory archive consumers.
pack = _pack_statistical_state
unpack = _unpack_statistical_state


def save_statistical_particles(path, data, *, checkpoint=True):
    """Atomically replace a file with a statistical population archive.

    Args:
        path: Filesystem path to the statistical NPZ archive.
        data: Native statistical population to serialize.
        checkpoint: True for a resumable CPU checkpoint, False for an analysis
            snapshot.

    Raises:
        ValueError: The CPU population fails storage validation.
        OSError: The temporary file cannot be written or the destination
            replaced.
    """
    header, arrays = _pack_statistical_state(data)
    header["kind"] = "checkpoint" if checkpoint else "analysis"
    dest = Path(path)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        name = Path(tmp.name)
        try:
            np.savez(tmp, header=json.dumps(header), **arrays)
            tmp.flush()
        except BaseException:
            name.unlink(missing_ok=True)
            raise
    try:
        os.replace(name, dest)
    finally:
        name.unlink(missing_ok=True)


def load_statistical_particles(path, *, checkpoint=True):
    """Read statistical particles from an analysis snapshot or CPU checkpoint.

    Args:
        path: Filesystem path to the statistical NPZ archive.
        checkpoint: True requires a resumable checkpoint. False accepts either
            archive kind.

    Returns:
        Owned CPU population with box and row identities restored.

    Raises:
        ValueError: The schema or data are invalid, or continuation was
            requested from an analysis snapshot.
        KeyError: A required archive field is missing.
        OSError: The archive cannot be opened.
    """
    with np.load(path, allow_pickle=False) as archive:
        header = json.loads(archive["header"].item())
        if header.get("kind") not in ("checkpoint", "analysis") or (
            checkpoint and header["kind"] != "checkpoint"
        ):
            raise ValueError(
                "a statistical checkpoint is required for continuation"
            )
        return _unpack_statistical_state(
            header, {k: archive[k] for k in archive.files if k != "header"}
        )
