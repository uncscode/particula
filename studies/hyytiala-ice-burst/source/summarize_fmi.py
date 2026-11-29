"""Summarize spatial and source-time matched FMI reflectivities."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def compare(rows, footprints):
    places = ["sip", "hemisphere"]
    out = {}
    for field in ["DBZH", "DBZH_median9", "ZDR_median9", "RHOHV_median9"]:
        state = {}
        for name in places:
            subset = [r for r in rows if r["location"] == name]

            def sec(val):
                return 3600 * int(val[:2]) + 60 * int(val[2:4]) + int(val[4:6])

            times = np.array(
                [
                    (sec(r["scan_start_utc"]) + sec(r["scan_end_utc"])) / 2
                    for r in subset
                ]
            )
            z = np.array([float(r[field]) for r in subset])
            source = next(
                r
                for r in footprints
                if r["population"] == name
                and r["interface_case"] == "central_m"
                and float(r["ground_flux_speed_quantile"]) == 0.5
            )
            target = 16 * 3600 + 18 * 60 + 30 - 60 * float(source["travel_min"])
            # Echo power units are additive on a linear scale. Interpolate linear ratios as well for ZDR.
            linear = 10 ** (z / 10) if field.startswith(("DBZH", "ZDR")) else z
            zi = np.interp(target, times, linear)
            value = (
                float(10 * np.log10(zi))
                if field.startswith(("DBZH", "ZDR"))
                else float(zi)
            )
            neighbors = np.searchsorted(times, target) + np.array([-1, 0])
            state[name] = dict(value=value, z=z, neighbors=z[neighbors])
        early = (times >= 14.5 * 3600) & (times < 15.5 * 3600)
        late = (times >= 15.5 * 3600) & (times < 16.5 * 3600)
        diff = state["sip"]["z"] - state["hemisphere"]["z"]
        out[field] = dict(
            same_time_diff_early_median=float(np.nanmedian(diff[early])),
            same_time_diff_late_median=float(np.nanmedian(diff[late])),
            same_time_diff_min_median_max=list(np.nanquantile(diff, [0, 0.5, 1])),
            finite_paired=int(np.sum(np.isfinite(diff))),
            source_time_values={name: state[name]["value"] for name in places},
            source_time_diff=state["sip"]["value"] - state["hemisphere"]["value"],
            bracketing_snapshot_diff_range=[
                float(
                    np.nanmin(state["sip"]["neighbors"])
                    - np.nanmax(state["hemisphere"]["neighbors"])
                ),
                float(
                    np.nanmax(state["sip"]["neighbors"])
                    - np.nanmin(state["hemisphere"]["neighbors"])
                ),
            ],
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cells", type=Path)
    p.add_argument("footprints", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(
        json.dumps(compare(load(a.cells), load(a.footprints)), indent=2) + "\n"
    )
