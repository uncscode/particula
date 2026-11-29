"""Unit-flux transport through open boundaries at Hyytiälä on 16 February 2024.

UTC minute labels denote interval starts. Each source releases at its minute
midpoint. The camera response maps number flux per unit source area to
number flux per unit camera area. Other fates retain unit inventory fractions.
"""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import warp as wp
from particula.coupling import FlowGrid
from particula.coupling.flow_replay import GridReplay
from particula.coupling.flows import SpatialFlow, UniformFlow
from particula.coupling.grid_inventory import InventoryLayout
from particula.coupling.grid_run import GridRun, Release
from particula.dynamics.parcel_motion import Particle

START = 870
STOP = 1075
CUTOFF = 950
QUIET = 1030
CAMERA_HALF_WIDTH = 1000.0
HEIGHT = 409.0
LAYOUT = InventoryLayout(("passive carrier marker",))
CHANNELS = ("local", "boundary_low", "boundary_high")


@dataclass(frozen=True)
class Geometry:
    upstream: float = 12000.0
    downstream: float = 4000.0
    half_width: float = 4000.0
    lid: float = 800.0
    dz: int = 50
    dt: int = 30
    speeds: int = 8
    dx_source: int = 500
    dy_source: int = 2000
    dz_source: float = 25


class EventWind(SpatialFlow):
    """Interpolate observed winds in time and height in a rotated local frame."""

    def __init__(self, path, wind_key):
        with np.load(path) as data:
            self.heights = data["height_agl_m"]
            self.minutes = data["minute_utc"]
            self.winds = data[wind_key]
            sounding = data["sounding"]
        axis = np.array([np.interp(HEIGHT, self.heights, v) for v in sounding.T])
        self.direction = axis / np.linalg.norm(axis)
        self.cross = np.array([-self.direction[1], self.direction[0]])

    def sample(self, xyz, time, *, device="cpu"):
        index = np.interp(START + time / 60, self.minutes, np.arange(len(self.minutes)))
        low = int(index)
        high = min(low + 1, len(self.minutes) - 1)
        profile = self.winds[low] + (index - low) * (self.winds[high] - self.winds[low])
        projected = profile @ np.array([self.direction, self.cross]).T
        air = np.zeros((len(xyz), 6))
        for i in (0, 1):
            air[:, i] = np.interp(xyz[:, 2], self.heights, projected[:, i])
        # Constant thermodynamic placeholders do not affect prescribed-speed trajectories.
        air[:, 3:] = (273.15, 100000.0, 0.003)
        return air


def frozen_slips(camera, n):
    """Equal-flux quantiles from samples ending by 15:50, before the peak."""
    with np.load(camera) as data:
        times = data["time"].astype("datetime64[us]")
        minute = (times - np.datetime64("2024-02-16")) / np.timedelta64(1, "m")
        selected = (minute > START) & (minute <= CUTOFF)
        speeds = data["sip_v"][selected].astype(float)
        flux = (
            data["sip"][selected].astype(float)
            * (data["right"] - data["left"])
            * speeds
        )
    mask = np.isfinite(flux) & np.isfinite(speeds) & (flux > 0) & (speeds > 0)
    v, weight = speeds[mask], flux[mask]
    order = np.argsort(v)
    v, weight = v[order], weight[order]
    cdf = (np.cumsum(weight) - weight / 2) / weight.sum()
    return np.interp((np.arange(n) + 0.5) / n, cdf, v)


def midpoints(low, high, step):
    n = round((high - low) / step)
    if n < 1 or abs(n * step - (high - low)) > 1e-8:
        raise ValueError("Release spacing must partition each source interval")
    return low + (np.arange(n) + 0.5) * step


def generate_layout(g, speeds):
    grid = FlowGrid(
        (round((g.upstream + g.downstream) / 1000), 2, round(g.lid / g.dz)),
        ((-g.upstream, g.downstream), (-g.half_width, g.half_width), (0, g.lid)),
        ("open", "open", "open", "open", "deposit", "open"),
    )
    cross = midpoints(-g.half_width, g.half_width, g.dy_source)
    local = midpoints(-g.upstream, g.downstream, g.dx_source)
    positions, classes, channels = [], [], []
    for channel, along, heights in (
        (0, local, [HEIGHT]),
        (1, [-g.upstream], midpoints(100, 400, g.dz_source)),
        (2, [-g.upstream], midpoints(400, 700, g.dz_source)),
    ):
        for x in along:
            for y in cross:
                for z in heights:
                    for speed in speeds:
                        positions.append((float(x), float(y), float(z)))
                        classes.append(float(speed))
                        channels.append(channel)
    position = np.asarray(positions)
    origins = np.array(grid.bounds)[:, 0]
    cell = np.floor((position - origins) / grid.spacing).astype(int)
    cell_indices = np.ravel_multi_index(cell.T, grid.shape)
    return grid, positions, classes, np.array(channels), list(map(str, cell_indices))


def terms(snapshot, channel_indices, source, norm, nminute):
    """Count terminal events by receiving minute, originating minute and source."""
    status = snapshot["status"]
    xy = snapshot["world"][:, :2]
    in_camera = np.all((xy >= -CAMERA_HALF_WIDTH) & (xy < CAMERA_HALF_WIDTH), axis=1)
    floor = status == 2
    escaped = status == 3
    if not np.all(floor | escaped | (status == 1)):
        raise AssertionError("A scheduled release was never launched")
    arrivals = np.floor(snapshot["event_time"] / 60).astype(int)
    # Include exact final-endpoint contacts in the last integration interval.
    arrivals = np.minimum(arrivals, nminute - 1)
    channel = np.tile(channel_indices, len(source) // len(channel_indices))
    results = {}
    for key, ic in zip(CHANNELS, range(len(CHANNELS)), strict=True):
        fates = np.zeros((4, nminute))
        terminal = np.zeros((3, nminute, nminute))
        for k, condition in enumerate(
            (floor & in_camera, floor & ~in_camera, escaped, status == 1)
        ):
            keep = (channel == ic) & condition
            numbers = np.bincount(source[keep], minlength=nminute)
            fates[k] = numbers / norm[ic]
            if k < 3:
                np.add.at(terminal[k], (arrivals[keep], source[keep]), 1.0)
        results[key] = (fates, terminal / norm[ic])
    return results


def simulate(
    data, target, name, g, device, wind_key, *, nminute=STOP - START, batch=12
):
    start = perf_counter()
    target.mkdir(parents=True, exist_ok=True)
    speeds = frozen_slips(data / "camera.npz", g.speeds)
    wind = EventWind(data / "wind-radar/winds/hybrid-wind.npz", wind_key)
    grid, xyz, slip, channels, cells = generate_layout(g, speeds)
    times = np.arange(0, nminute * 60 + g.dt, g.dt, dtype=float)
    replay = GridReplay.record(
        grid,
        wind,
        times,
        provenance="Hyytiälä station, lidar and sounding horizontal wind",
    )
    size = len(xyz)
    # Bound host memory while serializing the immutable Particula release inventory.
    batch = min(batch, max(1, 100_000 // size))
    norm = np.bincount(channels)
    horizon = int(np.ceil(max(700, HEIGHT) / min(speeds) / g.dt)) + 2
    totals = {
        key: (np.zeros((4, nminute)), np.zeros((3, nminute, nminute)))
        for key in CHANNELS
    }
    # Radius, density and mass are inert bookkeeping because slip is prescribed.
    radius, density = 0.00025, 917.0
    masses = (4 * np.pi / 3 * density * radius**3,)
    for first in range(0, nminute, batch):
        mins = np.arange(first, min(first + batch, nminute))
        # All particles are launched on exact minute midpoints.
        frame_ix = (mins * 60 + 30) // g.dt
        lo, hi = int(frame_ix[0]), min(len(replay.frames), int(frame_ix[-1]) + horizon)
        forcing = GridReplay(grid, replay.frames[lo:hi], replay.provenance)
        releases = []
        for j, fr in zip(mins, frame_ix, strict=True):
            for k in range(size):
                particle = Particle(
                    f"{j}.{k}", cells[k], xyz[k], radius, density, 1.0, masses, 0.0
                )
                releases.append(Release(particle, slip[k], int(fr - lo)))
        run = GridRun(
            forcing,
            LAYOUT,
            np.zeros((len(grid.volume), 1)),
            releases=releases,
            device=device,
        )
        for _ in forcing.frames:
            run.advance()
        snap = run.snapshot()
        if hi < len(replay.frames) and np.any(snap["status"] < 2):
            raise RuntimeError("A truncated batch still had suspended particles")
        budget = run.budget()
        total = sum(budget[k] for k in ("pending", "airborne", "deposited", "escaped"))
        np.testing.assert_allclose(
            total[[0, 2]], [len(releases), len(releases) * masses[0]], rtol=1e-10
        )
        records = terms(snap, channels, np.repeat(mins, size), norm, nminute)
        for key, (fates, terminal) in records.items():
            totals[key][0][:] += fates
            totals[key][1][:] += terminal
    totals["boundary"] = tuple(
        (a + b) * 0.5
        for a, b in zip(totals["boundary_low"], totals["boundary_high"], strict=True)
    )
    width = 2 * g.half_width
    areas = {
        "local": (g.upstream + g.downstream) * width,
        "boundary": 600 * width,
        "boundary_low": 300 * width,
        "boundary_high": 300 * width,
    }
    camera_area = (2 * CAMERA_HALF_WIDTH) ** 2
    minute = START + np.arange(nminute)
    output = dict(
        source_minute_utc=minute,
        arrival_minute_utc=minute,
        camera_area_m2=camera_area,
        slip_m_s=speeds,
        alongwind_unit_east_north=wind.direction,
        fate_labels=["camera", "other_ground", "exported", "airborne"],
        event_labels=["camera", "other_ground", "exported"],
    )
    for key, (fates, terminal) in totals.items():
        np.testing.assert_allclose(fates.sum(axis=0), 1, atol=2e-14)
        np.testing.assert_allclose(terminal.sum(axis=1), fates[:3], atol=2e-14)
        assert np.all(np.triu(terminal[0], 1) == 0)
        output[key] = terminal[0] * areas[key] / camera_area
        output[key + "_source_area_m2"] = areas[key]
        output[key + "_fate_fraction"] = fates
        output[key + "_event_fraction"] = terminal
        output[key + "_quiet_event_fraction"] = terminal[:, minute >= QUIET].sum(axis=1)
    np.savez_compressed(target / f"{name}.npz", **output)
    meta = dict(
        geometry=asdict(g),
        device=wp.get_device(device).name,
        warp=wp.__version__,
        wind=wind_key,
        release_minutes=nminute,
        resolved_records=nminute * size,
        records_per_minute=norm.tolist(),
        elapsed_seconds=perf_counter() - start,
    )
    (target / f"{name}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta), flush=True)


def reference(device):
    """Check native crossing time, camera contact and opposite-face escape analytically."""
    grid = FlowGrid(
        (4, 2, 4),
        ((-2000, 2000), (-1000, 1000), (0, 800)),
        ("open", "open", "open", "open", "deposit", "open"),
    )
    times = np.arange(0, 301, 30, dtype=float)
    replay = GridReplay.record(
        grid,
        UniformFlow((10, 0, 0), 273.15, 100000, 0.003),
        times,
        provenance="constant reference",
    )
    points = ((-1800, 0, 409), (500, 0, 409), (-2000, 0, 120), (-2000, 0, 700))
    for backend in dict.fromkeys(("cpu", device)):
        releases = []
        for idx, point in enumerate(points):
            ijk = np.floor(
                (np.array(point) - np.array(grid.bounds)[:, 0]) / grid.spacing
            ).astype(int)
            p = Particle(
                str(idx),
                str(np.ravel_multi_index(ijk, grid.shape)),
                point,
                0.00025,
                917,
                1,
                (1e-10,),
                0,
            )
            releases.append(Release(p, 2.0))
        run = GridRun(
            replay,
            LAYOUT,
            np.zeros((len(grid.volume), 1)),
            releases=releases,
            device=backend,
        )
        for _ in replay.frames:
            run.advance()
        snap = run.snapshot()
        np.testing.assert_array_equal(snap["status"], [2, 3, 2, 1])
        np.testing.assert_allclose(
            snap["world"][:, 0], [245, 2000, -1400, 1000], atol=1e-7
        )
        np.testing.assert_allclose(snap["event_time"], [204.5, 150, 60, -1], atol=1e-7)
        print(f"Uniform analytic reference passed on {backend}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        required=True,
        type=Path,
        help="Scientific replay root with camera.npz and wind-radar/winds",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cuda:0")
    parser.add_argument(
        "--case",
        choices=[
            "pilot",
            "primary",
            "refined",
            "domain",
            "wind",
            "domain-refined",
            "receptor-refined",
            "all",
        ],
        default="all",
    )
    args = parser.parse_args()
    reference(args.device)
    base = Geometry()
    refined = replace(base, speeds=16, dz=25, dt=15, dx_source=250, dz_source=12.5)
    settings = {
        "pilot": (base, 20, "lower_offset_fades"),
        "primary": (base, STOP - START, "lower_offset_fades"),
        "refined": (
            refined,
            STOP - START,
            "lower_offset_fades",
        ),
        "domain": (replace(base, upstream=15000), STOP - START, "lower_offset_fades"),
        "wind": (base, STOP - START, "lower_offset_held"),
        "domain-refined": (
            replace(refined, upstream=15000, dy_source=1000),
            STOP - START,
            "lower_offset_fades",
        ),
        "receptor-refined": (
            replace(refined, dx_source=125, dy_source=1000, dz_source=6.25),
            STOP - START,
            "lower_offset_fades",
        ),
    }
    for key, (geometry, minutes, wind_key) in settings.items():
        if args.case in (key, "all"):
            simulate(
                args.data,
                args.output,
                "open-flow" if key == "primary" else f"open-flow-{key}",
                geometry,
                args.device,
                wind_key,
                nminute=minutes,
            )
