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


def pack(data):
    """Flatten the complete CPU representation into named numeric arrays."""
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


def unpack(header, arrays):
    """Restore owned arrays after verifying their version and layout."""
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


def save_statistical_particles(path, data, *, checkpoint=True):
    """Atomically save an NPZ CPU continuation or detached analysis snapshot."""
    header, arrays = pack(data)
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
    """Read one statistical population; resume only from an exact checkpoint."""
    with np.load(path, allow_pickle=False) as archive:
        header = json.loads(archive["header"].item())
        if header.get("kind") not in ("checkpoint", "analysis") or (
            checkpoint and header["kind"] != "checkpoint"
        ):
            raise ValueError(
                "a statistical checkpoint is required for continuation"
            )
        return unpack(
            header, {k: archive[k] for k in archive.files if k != "header"}
        )
