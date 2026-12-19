"""Reduce the independent stage C sulfate/sucrose benchmark.

Accept either the complete OSF ZIP or an intact subset retaining original
paths. Verify every selected source header and transmission file jointly.
The compact output contains field sums, not original image data.
"""

import re
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl
from scans import registered
from scipy import ndimage as ndi

STAGE_C = "58c996833a6c62766e8d02db79254b99e537c74143402f73a15e47cab09d7e27"


def standard_fields(source):
    """Return summary rows and a digest over header and image bytes."""
    digest = sha256()
    records = []
    with ZipFile(source) as archive:
        headers = sorted(
            k
            for k in archive.namelist()
            if k.startswith("NH4SO4+Sucrose(complete)/")
            and k.endswith(".hdr")
            and "/Stage C/ShortStack" in k
        )
        assert len(headers) == 12
        for name in headers:
            label = name.split("/")[1]
            scan = Path(name).stem
            raw = archive.read(name)
            digest.update(raw)
            x, y, e = [
                np.fromstring(a, sep=",")[1:]
                for a in re.findall(
                    r"Points\s*=\s*\(([^)]+)\)", raw.decode(errors="replace")
                )[:3]
            ]
            files = sorted(
                k
                for k in archive.namelist()
                if k.startswith(name[:-4] + "_") and k.endswith(".xim")
            )
            assert len(files) == len(e)
            frames = [archive.read(f) for f in files]
            for frame in frames:
                digest.update(frame)
            ids = [int(np.argmin(abs(e - u))) for u in (278, 285.4, 288.6, 320)]
            if abs(e[ids[2]] - 288.6) > 0.1:
                assert scan in {"A170823028", "A170823031"}
                continue
            assert max(abs(e[ids] - np.array([278, 285.4, 288.6, 320]))) < 0.1
            data = np.array([np.loadtxt(BytesIO(frames[i])) for i in ids])
            assert data.shape == (4, len(y), len(x))
            records.extend(field(scan, label, x, y, e[ids], data))
    return pl.DataFrame(records), digest.hexdigest()


def field(scan, label, x, y, energies, data):
    """Use the fixed segmentation and registration without fitting."""
    ma, _, reg, _, level = registered(energies, data)
    area = np.diff(x).mean() * np.diff(y).mean()
    for method in ("main", "mask"):
        sums = []
        for m, edge in ma:
            if edge:
                continue
            mask = (
                ndi.binary_dilation(m, iterations=2) if method == "main" else m
            )
            raw = reg[[0, 3]][:, mask]
            if not (np.isfinite(raw).all() and (raw > 0).all()):
                continue
            od = -np.log(raw / level[[0, 3], None])
            sums.append((*list(od.sum(axis=1) * area), od.max()))
        a = np.array(sums)
        for subset in ("all", "limited"):
            g = a if subset == "all" else a[a[:, 2] <= 1.5]
            yield dict(
                recipe=label,
                scan=scan,
                method=method,
                subset=subset,
                eligible=sum(not edge for _, edge in ma),
                n=len(g),
                pre=g[:, 0].sum(),
                post=g[:, 1].sum(),
            )
