"""Replay the fixed CLOUD event stream through the native crossing predicate."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import warp as wp
from particula.gpu.kernels.crossings import crosses_upward

NATIVE_CUT = np.pi / 6 * (5e-9) ** 3


@wp.kernel
def classify(
    events: wp.array2d(dtype=wp.float64),
    inventory_cut: wp.float64,
    volume_cut: wp.float64,
    flags: wp.array(dtype=wp.int32),
):
    """Map both parent inventories and the product onto an equivalent volume."""
    i = wp.tid()
    first = events[i, 1]
    second = events[i, 2]
    product = events[i, 3]
    v1 = (first / inventory_cut) * volume_cut
    v2 = (second / inventory_cut) * volume_cut
    end = (product / inventory_cut) * volume_cut
    if (
        (first < inventory_cut) != (v1 < volume_cut)
        or (second < inventory_cut) != (v2 < volume_cut)
        or (product < inventory_cut) != (end < volume_cut)
    ):
        flags[i] = -1
    else:
        flags[i] = wp.int32(crosses_upward(wp.max(v1, v2), end, volume_cut))


def read_events(reader):
    """Count all accepted updates per box, observation interval and cause."""
    row_bytes = 4 * np.dtype(np.float64).itemsize
    header = reader.read(row_bytes)
    if len(header) != row_bytes:
        raise ValueError("missing event stream header")
    version, boxes, intervals, cut = np.frombuffer(header, dtype=np.float64)
    if (version, boxes, intervals) != (1, 64, 356) or not (0 < cut < np.inf):
        raise ValueError(f"unexpected CLOUD event stream header {header!r}")
    shape = (int(boxes), int(intervals), 2)
    totals = np.zeros(np.prod(shape), dtype=np.int64)
    events = np.zeros_like(totals)
    while data := reader.read(32768 * row_bytes):
        rows = np.frombuffer(data, dtype=np.float64).reshape(-1, 4)
        groups = rows[:, 0].astype(np.int32)
        flags = np.empty(len(rows), dtype=np.int32)
        wp.launch(
            classify,
            dim=len(rows),
            inputs=[
                wp.array(rows, dtype=wp.float64, device="cpu", copy=False),
                wp.float64(cut),
                wp.float64(NATIVE_CUT),
                wp.array(flags, dtype=wp.int32, device="cpu", copy=False),
            ],
            device="cpu",
        )
        if (flags < 0).any():
            raise ValueError("rounding changed the threshold classification")
        events += np.bincount(groups, minlength=events.size)
        totals += np.bincount(groups[flags == 1], minlength=totals.size)
    return events.reshape(shape), totals.reshape(shape), cut


def compare(libdir, output, frozen_path):
    """Compare native counts with the frozen and archived event ledgers."""
    reader, writer = os.pipe()
    with os.fdopen(reader, "rb") as stream:
        with os.fdopen(writer, "wb") as sink:
            child = subprocess.Popen(  # noqa: S603 - fixed local Python entry point
                [
                    sys.executable,
                    Path(__file__).with_name("observe.py"),
                    libdir,
                    output,
                    libdir / "prior",
                ],
                env={
                    **os.environ,
                    "CLOUD_CROSSING_FD": str(sink.fileno()),
                    "PYTHONPATH": frozen_path,
                },
                pass_fds=(sink.fileno(),),
            )
        try:
            events, counts, cut = read_events(stream)
        finally:
            stream.close()
            status = child.wait()
        if status:
            raise RuntimeError(f"frozen CLOUD simulation exited {status}")

    reference = np.load(libdir / "prior/box-crossings.npy")
    np.testing.assert_array_equal(counts, reference)
    interval_counts = counts.sum(axis=0)
    digest = hashlib.sha256(interval_counts.astype("<i8").tobytes()).hexdigest()
    # Pool the 64 independent 0.04 cm³ boxes on the native SI exposure scale.
    rates = pd.read_csv(output / "passages.csv")
    archive = pd.read_csv(Path(__file__).with_name("passages.csv"))
    pd.testing.assert_frame_equal(rates, archive, check_exact=True)
    dt = (rates.end_h - rates.start_h).to_numpy() * 3600
    exposure = counts.shape[0] * 0.04e-6 * dt[:, None]
    np.testing.assert_allclose(
        interval_counts / exposure,
        rates[["growth_cm3_s", "merger_cm3_s"]].to_numpy() * 1e6,
        rtol=1e-12,
        atol=0,
    )
    report = {
        "case": "10-signed-transfer/half_slow",
        "observer_device": "Warp CPU",
        "warp_version": wp.__version__,
        "frozen_gpu": wp.get_device("cuda:0").name,
        "passages_csv_sha256": hashlib.sha256(
            (output / "passages.csv").read_bytes()
        ).hexdigest(),
        "channels": ["growth", "merger"],
        "sample_volume_m3_per_box": 0.04e-6,
        "boxes": counts.shape[0],
        "intervals": counts.shape[1],
        "inventory_cut": float(cut),
        "comparison_volume_cut_m3": float(NATIVE_CUT),
        "accepted_updates": events.sum(axis=(0, 1)).tolist(),
        "crossings": interval_counts.sum(axis=0).tolist(),
        "mismatched_box_interval_channel_counts": int(
            (counts != reference).sum()
        ),
        "interval_counts_sha256": digest,
    }
    (output / "native-crossings.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
