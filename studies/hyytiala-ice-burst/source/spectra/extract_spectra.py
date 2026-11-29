"""Aggregate measured near-surface co/cross power by minute and eight native bins.

Uses rpgpy 0.17.0 to decode each group of complete acquisition records.
The full hourly array would require several GB, so split the hour at minute
boundaries using the RPG sample length recorded in the source file.
"""

import hashlib
import struct
from argparse import ArgumentParser
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from rpgpy import read_rpg

EXPECTED = {
    "9b773b117a0c4489771f8c05935a3464",
    "47e1ad2b6609cd849115f196d45496a3",
    "c3c6fc495f6c9024a98f2823423abf6d",
}


def sample_groups(path):
    with path.open("rb") as f:
        start = f.read(8)
        n = struct.unpack("<ii", start)[1]
        header = start + f.read(n)
        count = struct.unpack("<i", f.read(4))[0]
        group = []
        prev = None
        for _ in range(count):
            size_bytes = f.read(4)
            size = struct.unpack("<i", size_bytes)[0]
            record = f.read(size)
            assert len(record) == size
            sec = struct.unpack_from("<I", record)[0]
            minute = sec // 60
            if group and minute != prev:
                yield header, prev, group
                group = []
            prev = minute
            group.append(size_bytes + record)
        if group:
            yield header, prev, group
        assert not f.read(1)


def run(files, out):
    times = []
    v_all = []
    h_all = []
    counts = []
    nv = []
    nh = []
    epoch = datetime(2001, 1, 1)
    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / "minute.LV0"
        for path in files:
            with path.open("rb") as f:
                assert hashlib.file_digest(f, "md5").hexdigest() in EXPECTED
            for header, m, g in sample_groups(path):
                dest.write_bytes(header + struct.pack("<i", len(g)) + b"".join(g))
                h, d = read_rpg(dest)
                assert np.all(d["Time"] // 60 == m) and len(d["Time"]) == len(g)
                assert h["DualPol"] == 1 and h["CompEna"] == 1 and h["RngOffs"][1] == 36
                z = h["RAlts"][:36]
                w = -np.asarray(h["velocity_vectors"][0, :])
                time = epoch + timedelta(minutes=m)
                times.append(time.hour * 60 + time.minute)
                counts.append(len(g))
                for a, k in [(v_all, "VSpec"), (h_all, "HSpec")]:
                    # Zeros are below the compression filter or empty. Preserve power sums.
                    spec = d[k][:, :36, :].astype("f8")
                    a.append(spec.sum(axis=0).reshape(36, -1, 8).sum(axis=-1) / len(g))
                for a, k in [(nv, "VNoisePow"), (nh, "HNoisePow")]:
                    # Mean noise per rebinned velocity interval (8 out of 1,024 bins).
                    a.append(d[k][:, :36].mean(axis=0, dtype="f8") / 128)
    ix = np.argsort(times)
    t = np.asarray(times)[ix]
    assert np.array_equal(t, np.arange(14 * 60, 17 * 60))
    np.savez_compressed(
        out,
        minute=t,
        height_m=z,
        downspeed_m_s=w.reshape(-1, 8).mean(axis=1),
        samples=np.asarray(counts)[ix],
        vv=np.asarray(v_all, "f4")[ix],
        hh=np.asarray(h_all, "f4")[ix],
        noise_v=np.asarray(nv, "f4")[ix],
        noise_h=np.asarray(nh, "f4")[ix],
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("lv0", type=Path, nargs="+")
    args = p.parse_args()
    run(args.lv0, args.output)
