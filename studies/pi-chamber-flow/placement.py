"""Refit the six flow finalists at assumed WELAS offsets from the lidar."""

import argparse
from pathlib import Path

import pandas as pd
from fit import DATA, WORK
from joint import CASES, Instruments
from scripts.pi_chamber_lidar.data import member
from water import calibrate


def run(data, out):
    """Hold transport fixed and refit wet sources and gain at each position."""
    inst = Instruments(data)
    water = (
        pd.read_csv(member(data, "observations/microphysics.csv"))
        .set_index("case")
        .loc[list(CASES), "liquid_water_mg_m3"]
        .to_numpy()
    )
    finalists = pd.read_csv(out / "water_refinement.csv").query("nz == 32")
    keys = [
        "idx",
        "family",
        "speed",
        "length",
        "K",
        "tau",
        "width",
        "renewal",
        "gradient",
        "lid",
        "strength",
        "floor_rate",
    ]
    records = []
    for row in finalists[keys].to_dict("records"):
        # The single roll is sensitive to which side of the inlet is sampled.
        offsets = [0.0, 0.135, 0.5]
        if row["family"] == "single roll":
            offsets.extend([-0.135, -0.5])
        for x in offsets:
            fit, params, _, _ = calibrate(inst, water, row, 32, 22, counter_x=x)
            check, _, _, _ = calibrate(inst, water, row, 48, 36, params, x)
            records.append(
                dict(
                    idx=row["idx"],
                    family=row["family"],
                    speed_m_s=row["speed"],
                    counter_x_m=x,
                    fit_score=fit["joint_fit_with_water"],
                    reserved_size_error=check["joint_check_size"],
                    reserved_lidar_error=check["joint_check_lidar"],
                    reserved_joint_error=check["joint_check_both"],
                    water_error=check["water_relative_rms"],
                    max_export_over_feed=check["max_export_over_feed"],
                )
            )
    pd.DataFrame(records).to_csv(out / "counter_placement.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=WORK)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    run(args.data, args.out)
