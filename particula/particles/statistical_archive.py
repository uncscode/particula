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
    for box_index, box in enumerate(data.boxes):
        for key, value in box.packet.items():
            arrays[f"{box_index}.packet.{key}"] = value
        for field in fields(box):
            if field.name != "packet":
                arrays[f"{box_index}.{field.name}"] = np.asarray(
                    getattr(box, field.name)
                )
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
    for box_index in range(len(volume)):
        prefix = f"{box_index}.packet."
        packet = {
            field_name[len(prefix) :]: remaining.pop(field_name).copy()
            for field_name in list(remaining)
            if field_name.startswith(prefix)
        }
        state = {
            field.name: remaining.pop(f"{box_index}.{field.name}").copy()
            for field in fields(StatisticalParticleBox)
            if field.name != "packet"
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
    _write_statistical_archive(path, header, arrays)


def _write_statistical_archive(path, header, arrays):
    """Write numeric fields and JSON metadata by atomic destination replacement.

    Args:
        path: Destination on the same filesystem as the temporary archive.
        header: JSON-serializable schema and physical metadata.
        arrays: Named numeric arrays for the archive.
    """
    destination = Path(path)
    with NamedTemporaryFile(
        dir=destination.parent, delete=False
    ) as temporary_file:
        name = Path(temporary_file.name)
        try:
            np.savez(temporary_file, header=json.dumps(header), **arrays)
            temporary_file.flush()
        except BaseException:
            name.unlink(missing_ok=True)
            raise
    try:
        os.replace(name, destination)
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
            header,
            {
                field_name: archive[field_name]
                for field_name in archive.files
                if field_name != "header"
            },
        )
