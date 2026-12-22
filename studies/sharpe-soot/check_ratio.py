"""Verify paired absorption results and predict a second coating state.

No refit. All geometry offsets and dielectric coefficients are fixed from
the 200 nm six-signal challenge. Sizes are in nm. The ratio H compares
total absorption in a coated particle with the same seed before coating.
"""

import numpy as np
from rival import CORE
from scipy.optimize import brentq
from study import check_import
from verify import DATA, read
from witnesses import HC, powers, response


def forward(t):
    """Check independent one-band solutions including the fitted gains."""
    for r in t["enhancement"].filter(valid=True).iter_rows(named=True):
        w = r["wave"]
        ref = t["witnesses"].filter(model="base", wave=w).row(0, named=True)
        y = powers(
            w,
            complex(r["core_n"], r["core_k"]),
            complex(r["host_n"], r["host_k"]),
            r["dc"],
            r["d"],
        )
        np.testing.assert_allclose(
            [y[0] / y[2], y[4], y[4] * y[0] / y[2]],
            [r["H"], r["share"], r["enhancement"]],
            rtol=1e-8,
        )
        if r["gain"] is not None:
            measured = y[:4] * (
                1 + np.repeat([r["coat_gain"], r["bare_gain"]], 2)
            )
            reference = np.array(
                [
                    ref[key]
                    for key in [
                        "total_abs",
                        "total_sca",
                        "bare_abs",
                        "bare_sca",
                    ]
                ]
            )
            delta = abs((measured - reference) / (measured + reference)).max()
            np.testing.assert_allclose(delta, r["error"], atol=1e-8)
            if (
                delta > 0.050001
                or max(abs(r["coat_gain"]), abs(r["bare_gain"]))
                > r["gain"] + 1e-7
            ):
                raise ValueError("Channel or number constraint failed")


def stress(core, host, dc, base_abs, reference_ratio):
    """Change only the thickest state in a two-state check at 870 nm."""

    def relative(scale, diameter):
        coat = host.real + 1j * host.imag * scale
        a = powers(870.0, core, coat, dc, diameter)[0]
        return a / base_abs / reference_ratio

    for d in [398.0, 400.0, 402.0]:
        multiplier = brentq(lambda k, d=d: relative(k, d) - 1, 0.3, 1.0)
        yield relative(1.0, d), relative(0.9, d), multiplier


def thickness(t):
    """Predict H at several coating thicknesses for all feasible matches."""
    data = t["dielectric"].filter(edge_width=0.25)
    waves = np.array([450.0, 532.0, 870.0])
    sizes = np.array([150.0, 200.0, 300.0, 400.0, 500.0])[:, None]
    output = []
    shifts = []
    table = t["paired_optics"]
    rows = table.filter(table["valid"] & (table["score"] <= 1))
    for row in [None, *rows.iter_rows(named=True)]:
        lines = (
            t["paired_lines"].filter(job=row["job"])
            if row
            else data.filter(model="base", width=0.35)
        )
        m = []
        for p in ["core", "host"]:
            g = {
                (p, "common"): data.filter(phase=p, model="common", width=0.25)
                .select("energy", "strength")
                .to_numpy()
                .T,
                (p, "valence"): lines.filter(phase=p)
                .select("energy", "strength")
                .to_numpy()
                .T,
            }
            m.append(response(HC / waves, g, p, "valence"))
        dc = CORE + row["core"] if row else CORE
        d = sizes + row["coat"] if row else sizes
        y = powers(waves, *m, dc + np.zeros_like(d), d)
        h = y[:, :, 0] / y[:, :, 2]
        if row is None:
            ref = h
            continue
        if y[1, :, 4].max() >= row["cap"]:
            raise ArithmeticError("Power share")
        rel = h / ref
        output.append(rel)
        shifts.extend(
            stress(m[0][-1], m[1][-1], dc, y[1, -1, 0], ref[3, -1] / ref[1, -1])
        )
        print("job", row["job"], "200 nm rival/reference H", rel[1])
    print("400 nm size and material test, min and max")
    print("Original ratio, 90% loss coefficient, restoring multiplier")
    print(np.min(shifts, axis=0), np.max(shifts, axis=0))
    result = np.stack(output)
    print("Matched jobs", rows["job"].to_list())
    for j, w in enumerate(waves):
        for i, d in enumerate(sizes.ravel()):
            f = result[:, i, j]
            ratio = f / result[:, 1, j]
            print(int(w), int(d), f.min(), f.max(), ratio.min(), ratio.max())


def structure(t):
    """Check the bare and coated aggregate comparison at 532 nm."""
    for model in ["base", "third"]:
        ref = t["witnesses"].filter(wave=532, model=model).row(0, named=True)
        for style in ["open", "close"]:
            z = t["cluster_result"].filter(
                wave=532, width=12, order=26, style=style, model=model
            )
            h = (
                z.filter(coated=True)["a_um2"][0]
                / z.filter(coated=False)["a_um2"][0]
            )
            print(
                model,
                style,
                "aggregate H",
                h,
                "sphere H",
                ref["total_abs"] / ref["bare_abs"],
            )


if __name__ == "__main__":
    check_import()
    tables = read(DATA)
    forward(tables)
    thickness(tables)
    structure(tables)
