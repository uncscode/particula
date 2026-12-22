"""Check whole measured k curves from Shetty et al., Mendeley version 2."""

import hashlib
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import polars as pl
from budget import MODES, WAVES, cross_sections

from optics import SOOT, index, sphere


def extract(source, out):
    """Read wavelength-paired C:R. Identify repeated samples by spectrum."""
    # Only parse the pinned public workbook.
    expected = (
        "d3ac44bde10b8a8bcfba7c6c33a6b906f833ed2051b3e0000326607fe77489ea"
    )
    path = source / "fire.xlsx"
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Unexpected RI table")
    with ZipFile(path) as z:
        ss = [
            "".join(i.itertext())
            for i in ET.fromstring(z.read("xl/sharedStrings.xml"))  # noqa: S314
        ]
        xml = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))  # noqa: S314
        rows = xml.findall(".//{*}row")
        data = []
        for r in rows:
            values = {}
            for c in r:
                v = c.findtext("{*}v")
                if v:
                    values[c.get("r").rstrip("0123456789")] = (
                        ss[int(v)] if c.get("t") == "s" else float(v)
                    )
            data.append(values)
    primary = list("CDEFGHIJKLMNOPQR")
    later = [k for k in data[0] if k not in primary]
    if not all(data[1][k] == "k" for k in primary + later):
        raise ValueError("Missing k header")
    paired = [r for r in data[2:] if "B" in r]
    w = np.array([r["B"] for r in paired])[::-1]

    def get(keys):
        return np.array([[r[k] for r in paired][::-1] for k in keys])

    x = get(primary)
    y = get(later)
    gaps = np.max(abs(x[:, None] - y[None, :]), axis=-1)
    if not (np.all(np.diff(w) > 0) and w.min() < 450 and w.max() > 870):
        raise ValueError("Insufficient coverage")
    duplicates = [
        dict(
            column=key,
            header=data[0][key],
            nearest=primary[i],
            max_delta=gaps[i, j],
        )
        for j, (key, i) in enumerate(zip(later, gaps.argmin(0), strict=True))
    ]
    pl.DataFrame(duplicates).write_csv(out / "duplicates.csv")
    rows = []
    for key, spectrum in zip(primary, x, strict=True):
        for q in (*WAVES, 405.0, 532.0, 781.0, 950.0, 1064.0):
            j = np.searchsorted(w, q)
            rows.append(
                dict(
                    sample=data[0][key],
                    column=key,
                    wave=q,
                    left=w[j - 1],
                    right=w[j],
                    k_left=spectrum[j - 1],
                    k_right=spectrum[j],
                    k=np.interp(q, w, spectrum),
                )
            )
    samples = pl.DataFrame(rows)
    original = pl.col("wave").is_in(WAVES)
    samples.filter(original).write_csv(out / "wildfire.csv")
    samples.filter(~original).write_csv(out / "extra_bands.csv")


def trials(data, d, f):
    """Keep four bands linked, with no rescaling or fitted slope."""
    table = pl.read_csv(data / "wildfire.csv")
    curves = table["k"].to_numpy().reshape(-1, len(WAVES))
    labels = table["sample"].unique(maintain_order=True).to_list()
    if len(curves) != len(labels) or not np.all(
        np.isfinite(curves) & (curves >= 0)
    ):
        raise ValueError("Partial or unphysical data")
    for size in [d, 150.0]:
        for n in [1.49, 1.46, 1.52, 1.6, 1.7, 1.31, 1.28, 1.34]:
            a, e = sphere(size, WAVES, n + 1j * curves)
            for mode in MODES:
                ab, sc = cross_sections(
                    size, WAVES, f, mode, index(WAVES), SOOT
                )
                ratio = a * 1e12 / ab
                scat = (e - a) * 1e12 / sc
                for i, sample in enumerate(labels):
                    gap = abs(ratio[i] - 1)
                    yield dict(
                        sample=sample,
                        mode=mode,
                        n=n,
                        d_nm=size,
                        endpoints=gap[[0, -1]].max(),
                        all_four=gap.max(),
                        scattering=abs(scat[i] - 1).max(),
                        **{
                            f"ratio_{int(w)}": v
                            for w, v in zip(WAVES, ratio[i], strict=True)
                        },
                    )


def run(data, out, d, f):
    """Write every test, including curves far from the target."""
    frame = pl.DataFrame(list(trials(data, d, f)))
    frame.write_csv(out / "fire_trials.csv")
    pl.DataFrame(list(mixtures(data, d, f))).write_csv(out / "fire_mixes.csv")


def mixtures(data, d, f):
    """Exploratory external populations of whole measured k spectra."""
    from spectra import _solve

    table = pl.read_csv(data / "wildfire.csv")
    curves = table["k"].to_numpy().reshape(-1, len(WAVES))
    labels = table["sample"].unique(maintain_order=True).to_list()
    for n in [1.31, 1.49, 1.28, 1.34]:
        a, e = sphere(d, WAVES, n + 1j * curves)
        for mode in MODES:
            ab, sc = cross_sections(d, WAVES, f, mode, index(WAVES), SOOT)
            rel = 1e12 * np.column_stack([a / ab, (e - a) / sc])
            m = len(a)
            for case, take in [
                ("endpoints", [0, 3]),
                ("four", list(range(4))),
                ("both", list(range(8))),
            ]:
                mat = rel[:, take].T - 1
                con = np.concatenate([mat, -mat])
                res = _solve(
                    np.r_[np.zeros(m), 1],
                    A_ub=np.column_stack([con, -np.ones(len(con))]),
                    b_ub=np.zeros(len(con)),
                    A_eq=[np.r_[np.ones(m), 0]],
                    b_eq=[1],
                )
                if not res.success:
                    raise ValueError(res.message)
                wt = res.x[:-1]
                err = abs(wt @ rel - 1)
                np.testing.assert_allclose(res.fun, err[take].max(), atol=1e-8)
                yield dict(
                    n=n,
                    mode=mode,
                    fit=case,
                    residual=res.fun,
                    abs_error=err[:4].max(),
                    sca_error=err[4:].max(),
                    **dict(zip(labels, wt, strict=True)),
                )
