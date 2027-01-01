"""Versioned checkpoints for statistical subgroup transport and continuation."""

import json

import numpy as np

from particula.particles.statistical_archive import (
    _pack_statistical_state,
    _unpack_statistical_state,
    _write_statistical_archive,
)
from particula.particles.statistical_exchange import _next_exchange_origin
from particula.particles.statistical_particle_data import (
    StatisticalParticleData,
)
from particula.particles.statistical_transport import (
    StatisticalParticleTransport,
)


def save_statistical_transport(path, transport):
    """Save fitted source calibrations and the current direct transport state.

    Pairs from one network use version 2 so a reader cannot silently
    discard shared origins. Independent sources retain version 1.

    Args:
        path: Destination NPZ checkpoint.
        transport: Native CPU transport session, including current boundaries.
    """
    headers = []
    arrays = {}
    for parcel, box in enumerate(transport._sources):
        source = StatisticalParticleData(
            (box,),
            transport._source_species[parcel],
            transport.volume[parcel : parcel + 1],
            transport._core[parcel],
            transport._capacity[parcel] - transport._core[parcel],
            (transport._box_ids[parcel],),
        )
        header, fields = _pack_statistical_state(source)
        headers.append(header)
        arrays.update(
            {f"source{parcel}.{key}": value for key, value in fields.items()}
        )
    arrays.update(
        weights=transport._weights,
        starts=transport._starts,
        applied=transport._applied,
        mapped=np.array(transport._mapped),
        relabeled=np.array(transport._relabeled),
    )
    header = dict(
        version=1,
        sources=headers,
        diameter_ratio=transport._ratio,
        subgroups_per_row=transport._limit,
    )
    if transport._shared_origin_starts is not None:
        # Older readers must not silently resume a shared pair as unrelated.
        header.update(
            version=2, shared_origin_starts=transport._shared_origin_starts
        )
    _write_statistical_archive(path, header, arrays)


def load_statistical_transport(path):
    """Restore the immutable source fits and each parcel's current layout.

    Args:
        path: CPU transport checkpoint made by save_statistical_transport.

    Returns:
        Detached single- or two-parcel transport session suitable for CPU or
        Warp continuation.

    Raises:
        ValueError: The checkpoint schema, layout or ledger is invalid.
        KeyError: The archive is missing a required field.
    """
    with np.load(path, allow_pickle=False) as archive:
        header = json.loads(archive["header"].item())
        version = header.get("version")
        if version not in (1, 2) or len(header["sources"]) not in (1, 2):
            raise ValueError("invalid transport checkpoint schema")
        sources = []
        for index, source_header in enumerate(header["sources"]):
            prefix = f"source{index}."
            fields = {
                key[len(prefix) :]: archive[key]
                for key in archive.files
                if key.startswith(prefix)
            }
            sources.append(_unpack_statistical_state(source_header, fields))
        transport = StatisticalParticleTransport.from_populations(
            *sources,
            diameter_ratio=header["diameter_ratio"],
            subgroups_per_row=header["subgroups_per_row"],
        )
        if version == 2:
            _restore_shared_origins(transport, header["shared_origin_starts"])
        relabeled = archive["relabeled"]
        weights, starts, applied, mapped = (
            archive[key] for key in ("weights", "starts", "applied", "mapped")
        )
    if (
        weights.shape != transport._weights.shape
        or weights.dtype != np.float64
        or not np.all(np.isfinite(weights) & (weights >= 0))
        or transport._endpoints_underflow(weights)
        or starts.shape != weights.shape
        or starts.dtype != bool
        or np.any(starts & (weights == 0))
        or applied.shape != transport._applied.shape
        or applied.dtype != np.float64
        or not np.all((applied >= 0) & (applied <= 1))
        or mapped.shape != applied.shape
        or relabeled.shape != applied.shape
        or relabeled.dtype != bool
        or mapped.dtype != bool
        or np.any(mapped & ~relabeled)
    ):
        raise ValueError("invalid transport checkpoint ledger")
    # Each catalog entry originates in exactly one parcel. Relative
    # tolerance permits accumulated transfer roundoff at any source weight.
    source_weight = transport._weights.sum(axis=0)
    with np.errstate(over="ignore"):
        conserved = np.allclose(
            weights.sum(axis=0), source_weight, rtol=1e-12, atol=0
        )
    if not conserved:
        raise ValueError("transport checkpoint changes source multiplicities")
    for parcel in range(len(sources)):
        active = weights[parcel] > 0
        if not mapped[parcel] and np.any(
            active & (transport._weights[parcel] == 0)
        ):
            raise ValueError("unmapped parcel contains an incoming subgroup")
        if not relabeled[parcel] and not np.array_equal(
            starts[parcel], transport._starts[parcel] & active
        ):
            raise ValueError("unmodified parcel has different row boundaries")
    transport._weights, transport._starts = weights, starts
    transport._applied, transport._mapped = applied, mapped.tolist()
    transport._relabeled = relabeled.tolist()
    _validate_restored_rows(transport)
    return transport


def _restore_shared_origins(transport, starts):
    """Restore the ID space shared by two selected boxes of one network.

    Version one stored only separate source boxes. Equal local IDs alone
    cannot establish that those sources shared a population.
    """
    if (
        not isinstance(starts, list)
        or len(starts) != 2
        or len(set(transport._box_ids)) != 2
    ):
        raise ValueError("invalid shared transport origins")
    # Unselected boxes may reserve gaps between the two saved ranges.
    minimum = _next_exchange_origin(box.packet for box in transport._sources)
    for index in sorted(range(2), key=transport._box_ids.__getitem__):
        start = starts[index]
        if type(start) is not int or not minimum <= start <= 2**63:
            raise ValueError("invalid shared transport origins")
        minimum = start
        packet = transport._sources[index].packet
        if "exchange_origin" not in packet:
            minimum += len(packet["row"])
            if minimum > np.iinfo(np.int64).max:
                raise ValueError("invalid shared transport origins")
    transport._shared_origin_starts = tuple(starts)


def _validate_restored_rows(transport):
    """Check capacity and physical compatibility after restoring boundaries.

    Args:
        transport: Restored CPU session with validated source-weight ledgers.

    Raises:
        ValueError: A row violates a storage or physical mapping constraint.
    """
    for parcel in range(len(transport._sources)):
        rows = transport.get_row_members(parcel)
        if len(rows) > transport._capacity[parcel] or any(
            not transport._starts[parcel, members[0]]
            or len(members) > transport._limit
            for members in rows
        ):
            raise ValueError("invalid transport checkpoint boundaries")
        if transport._mapped[parcel] and any(
            np.ptp(transport._classes[members]) != 0
            or transport._diameter[members].max()
            > transport._ratio * transport._diameter[members].min()
            for members in rows
        ):
            raise ValueError("incompatible subgroups in mapped checkpoint row")
