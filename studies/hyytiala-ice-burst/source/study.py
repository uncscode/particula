# %% Hyytiälä ground-flux reference and independent prescribed-speed trajectories
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from particula.particles.properties.number_spectrum import get_rebinned_number_spectrum

HERE = Path(__file__).resolve().parent
CLASSES = ("hemisphere", "sip")


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def json_dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def camera():
    data = np.load(HERE / "camera.npz")
    assert (np.diff(data["time"]) == 60_000_000).all()
    left, right = (data[key].astype(float) for key in ("left", "right"))
    np.testing.assert_array_equal(left[1:], right[:-1])
    # Bin zero has a zero lower edge and no measured classified particles.
    native = np.r_[left[1:], right[-1]]
    counts, speeds = {}, {}
    for name in (*CLASSES, "droplet"):
        psd = np.nan_to_num(data[name].astype(float))
        assert (psd >= 0).all() and np.all(psd[:, 0] == 0)
        counts[name] = psd * (right - left)
        coarse = np.unique(np.r_[native[::4], native[-1]])
        grouped = get_rebinned_number_spectrum(counts[name][:, 1:], native, coarse)
        np.testing.assert_allclose(
            grouped.bin_number_density.sum(1),
            counts[name].sum(1),
            rtol=1e-12,
            atol=1e-12,
        )
        speeds[name] = data[name + "_v"].astype(float)
    return counts, speeds, (left + right) / 2


def reference(dest):
    counts, speeds, diameter = camera()
    times = np.arange(1, 210)
    signed = {n: np.nansum(counts[n] * speeds[n], axis=1) for n in counts}
    down = {n: np.nansum(counts[n] * np.maximum(speeds[n], 0), axis=1) for n in counts}
    rows = []
    for start, end in [(0, 60), (60, 120), (60, 150), (15, 45), (75, 105)]:
        ix = (times > start) & (times <= end)
        f = {n: float(signed[n][ix].mean()) for n in counts}
        d = {n: float(down[n][ix].mean()) for n in counts}
        row = dict(
            start=start,
            end=end,
            signed_per_parent=f["sip"] / (f["droplet"] - f["hemisphere"] / 2),
            signed_per_pair=2 * f["sip"] / f["hemisphere"],
            down_per_pair=2 * d["sip"] / d["hemisphere"],
            signed_sip=f["sip"],
            signed_hemisphere=f["hemisphere"],
            signed_drop=f["droplet"],
            down_sip=d["sip"],
            down_pair=d["hemisphere"] / 2,
        )
        for n in counts:
            a = counts[n][ix]
            row[n + "_speed_coverage"] = a[np.isfinite(speeds[n][ix])].sum() / a.sum()
        rows.append(row)
    write_rows(dest / "reference.csv", rows)
    assert round(rows[2]["signed_per_parent"], 1) == 1.2
    return rows


def quantiles(x, w, q):
    order = np.argsort(x)
    x, w = x[order], w[order]
    return np.interp(q, (np.cumsum(w) - w / 2) / w.sum(), x)


def events(mode="observed"):
    counts, speeds, diameter = camera()
    payload = []
    for kind, name in enumerate(CLASSES):
        n, v = counts[name], speeds[name].copy()
        if mode != "observed":
            q = {"slow": 0.10, "median": 0.50, "fast": 0.90}[mode]
            valid = (n > 0) & (v > 0) & np.isfinite(v)
            for j in np.where(np.any((n > 0) & ~np.isfinite(v), axis=0))[0]:
                # Local diameter neighbors provide support in sparse large bins.
                ix = valid & (np.abs(diameter - diameter[j]) <= 0.00010)
                if ix.sum() < 10:
                    ix = valid
                v[~np.isfinite(v[:, j]), j] = quantiles(v[ix], n[ix], q)
        i, j = np.where((n > 0) & np.isfinite(v) & (v > 0))
        payload.append(
            np.column_stack(
                (
                    i + 0.5,
                    np.full(len(i), kind),
                    v[i, j],
                    n[i, j] * v[i, j],
                    diameter[j],
                )
            )
        )
    return np.vstack(payload).T


def tracks():
    table = np.genfromtxt(
        HERE / "radar-heights.csv",
        delimiter=",",
        names=True,
        encoding="utf8",
        dtype=None,
    )
    active = table["interface_identified"] == 1
    values = {}
    for key in (
        "central_m",
        "low_m",
        "high_m",
        "central_1min_m",
        "central_9min_m",
        "fixed_minus26_db_m",
    ):
        use = active & np.isfinite(table[key])
        values[key] = table["minute_after_1430"][use], table[key][use]
    return values


def altitude(label, nodes):
    if label.startswith("fixed"):
        return (
            np.full_like(nodes, float(label.split("_")[1]))
            if label[6].isdigit()
            else np.interp(nodes, *tracks()[label])
        )
    return np.interp(nodes, *tracks()[label])


def cases(pilot):
    base = dict(
        track="central_m",
        depth=1.0,
        speed_scale=1.0,
        delay=0.0,
        impute="observed",
        crossing="latest",
        step=0.5,
        offset=0.0,
        stop=209.0,
    )
    configs = []

    def add(label, **kwargs):
        configs.append(dict(case=label, **(base | kwargs)))

    for h in [0, 500, 1000]:
        add("fixed_" + str(h), track="fixed_" + str(h))
    add("radar")
    if pilot:
        return configs
    for track in ["low_m", "central_m", "high_m"]:
        for depth in [0.25, 0.5, 0.75, 1.0]:
            for scale in [0.5, 0.75, 1.0, 1.25]:
                for lag in [0.0, 5.0, 10.0, 20.0]:
                    add(
                        f"sweep_{track}_{depth}_{scale}_{lag}",
                        track=track,
                        depth=depth,
                        speed_scale=scale,
                        delay=lag,
                    )
    for mode in ["slow", "median", "fast"]:
        for track in ["low_m", "central_m", "high_m"]:
            add("missing_" + mode + "_" + track, impute=mode, track=track)
    for label in ["central_1min_m", "central_9min_m", "fixed_minus26_db_m"]:
        add(label, track=label)
    for end in [120.0, 150.0, 180.0]:
        add("truncate_" + str(end), stop=end)
    for step in [0.25, 1.0, 2.0]:
        add("step_" + str(step), step=step)
    for offset in [-0.499, 0.499]:
        add("minute_offset_" + str(offset), offset=offset)
    add("earliest", crossing="earliest")
    return configs


def arrays(caseset, ev):
    nodes = np.arange(0, 150.00001, caseset[0]["step"])
    heights = np.stack([altitude(c["track"], nodes) * c["depth"] for c in caseset])
    return nodes, heights


def cpu_one(c, ev):
    arrivals, k, v, _, _ = ev
    nodes, heights = arrays([c], ev)
    dest = np.full(len(k), np.nan)
    hits = np.zeros(len(k), int)
    arrival = arrivals + c["offset"] - np.where(k == 1, c["delay"], 0)
    speed = v * np.where(k == 1, c["speed_scale"], 1.0)
    prev = nodes[0] + heights[0, 0] / (60 * speed)
    for i in range(1, len(nodes)):
        curr = nodes[i] + heights[0, i] / (60 * speed)
        ok = ((prev <= arrival) & (arrival < curr)) | (
            (curr < arrival) & (arrival <= prev)
        )
        replace = ok if c["crossing"] == "latest" else ok & (hits == 0)
        dest[replace] = nodes[i - 1] + (arrival[replace] - prev[replace]) / (
            curr[replace] - prev[replace]
        ) * (nodes[i] - nodes[i - 1])
        hits += ok
        prev = curr
    return dest, hits


def run_gpu(group, ev):
    import warp as wp
    from transport_gpu import paths

    nodes, heights = arrays(group, ev)

    def d(x):
        return wp.array(
            np.ascontiguousarray(x, dtype="float64"), dtype=wp.float64, device="cuda:0"
        )

    def par(key):
        return d([c[key] for c in group])

    shape = (len(group), ev.shape[1])
    output = wp.empty(shape, dtype=wp.float64, device="cuda:0")
    hits = wp.empty(shape, dtype=wp.int32, device="cuda:0")
    wp.launch(
        paths,
        dim=shape,
        inputs=[
            d(ev[0]),
            d(ev[1]),
            d(ev[2]),
            d(nodes),
            d(heights),
            par("speed_scale"),
            par("delay"),
            par("offset"),
            d([c["crossing"] == "latest" for c in group]),
            len(nodes),
            output,
            hits,
        ],
        device="cuda:0",
    )
    source = output.numpy()
    source[source < -900] = np.nan
    return source, hits.numpy()


def totals(c, ev, source, hits):
    t, k, v, f, diam = ev
    retained = t < c["stop"]
    row = c.copy()
    for name, lo, hi in [
        ("early", 0, 60),
        ("late", 60, 120),
        ("inner_early", 15, 45),
        ("inner_late", 75, 105),
    ]:
        pick = retained & (source >= lo) & (source < hi)
        d = f[pick & (k == 1)].sum() / (hi - lo)
        h = f[pick & (k == 0)].sum() / (2 * (hi - lo))
        row[name + "_sip"] = d
        row[name + "_pair"] = h
        row[name + "_ratio"] = d / h if h > 0 else float("nan")
    row["late_over_early"] = row["late_ratio"] / row["early_ratio"]
    for kin, name in [(0, "hem"), (1, "sip")]:
        valid = (k == kin) & (source >= 0) & (source < 120) & retained
        row[name + "_ambiguous_fraction"] = f[valid & (hits > 1)].sum() / f[valid].sum()
    return row


def bootstrap(ev, src, dest):
    # Simultaneously resample daughter and hemisphere source-time blocks in each hour.
    phase = []
    for lo in (0, 60):
        select = (src >= lo) & (src < lo + 60)
        idx = (src[select] - lo).astype(int)
        phase.append(
            np.stack(
                [
                    np.bincount(
                        idx, weights=ev[3, select] * (ev[1, select] == k), minlength=60
                    )
                    for k in (0, 1)
                ]
            )
        )
    rows = []
    for length in (5, 10, 15, 20):
        rng = np.random.default_rng(71239)
        ratios = []
        for a in phase:
            starts = rng.integers(0, 60, (6000, 60 // length))
            ix = (starts[:, :, None] + np.arange(length)) % 60
            h, s = a[:, ix].sum(axis=(2, 3))
            ratios.append(2 * s / h)
        contrast = ratios[1] / ratios[0]
        rows.append(
            dict(
                block_minutes=length,
                replicates=len(contrast),
                **{
                    key: val
                    for key, val in zip(
                        ["q025", "median", "q975"],
                        np.quantile(contrast, [0.025, 0.5, 0.975]),
                    )
                },
            )
        )
    write_rows(dest / "block-resampling.csv", rows)


def simulate(dest, pilot):
    from collections import defaultdict
    from time import perf_counter

    import warp as wp

    wp.init()
    assert wp.get_device("cuda:0").is_cuda
    groups = defaultdict(list)
    for c in cases(pilot):
        groups[c["impute"], c["step"]].append(c)
    rows = []
    check = []
    paths_count = 0
    start = perf_counter()
    for (mode, step), group in groups.items():
        ev = events(mode)
        for start_id in range(0, len(group), 24):
            batch = group[start_id : start_id + 24]
            sources, hits = run_gpu(batch, ev)
            paths_count += sources.size
            for c, src, multi in zip(batch, sources, hits):
                rows.append(totals(c, ev, src, multi))
                if c["case"] in (
                    "fixed_0",
                    "fixed_500",
                    "radar",
                    "earliest",
                    "step_0.25",
                ):
                    cpu, ch = cpu_one(c, ev)
                    np.testing.assert_array_equal(ch, multi)
                    np.testing.assert_allclose(cpu, src, equal_nan=True, atol=1e-10)
                    check.append(c["case"])
                if c["case"] == "radar" and not pilot:
                    np.savez_compressed(
                        dest / "central-trajectories.npz",
                        events=ev,
                        source=src,
                        crossings=multi,
                    )
                    bootstrap(ev, src, dest)
    write_rows(dest / ("pilot.csv" if pilot else "transport.csv"), rows)
    json_dump(
        dest / ("pilot-run.json" if pilot else "transport-run.json"),
        dict(
            backend="Warp CUDA",
            device=wp.get_device("cuda:0").name,
            warp=wp.__version__,
            scenarios=len(rows),
            trajectory_cases=paths_count,
            cpu_parity=check,
            seconds=perf_counter() - start,
        ),
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("stage", choices=["reference", "pilot", "production"])
    arg.add_argument("--dest", type=Path, default=HERE)
    opts = arg.parse_args()
    opts.dest.mkdir(parents=True, exist_ok=True)
    if opts.stage == "reference":
        reference(opts.dest)
    else:
        simulate(opts.dest, opts.stage == "pilot")
