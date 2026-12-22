"""Secondary morphology and absorption checks at a fixed mass ledger."""

import csv
import sys
from itertools import product
from pathlib import Path

import numpy as np
import polars as pl
from relief import PITCH, SOOT, design, index, layers, solve

from optics import mix


def settings():
    """Specify depth, host-loss and lateral mixing controls."""
    for wave, layout, load in product([450, 870], ["middle", "split"], [1, 2]):
        if load == 1:
            yield wave, layout, load, "light"
        elif layout == "middle":
            yield wave, layout, load, "shuffle"
            yield wave, layout, load, "uniform"
        if load == 2:
            yield wave, layout, load, "clear"


def run(exe, folder, target):
    """Compute the secondary directional checks sequentially."""
    sites = pl.read_csv(folder / "flaming.csv")
    with target.open("x", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            "wave layout refine load rule id dx dy dz "
            "voxels soot_voxels abs_um2 ext_um2 soot_um2 control".split()
        )
        for wave, layout, load, control in settings():
            use = sites
            if control == "shuffle":
                inside = sites["eligible"].to_numpy() > 0
                mask = sites["soot"].to_numpy().copy()
                mask[inside] = np.random.default_rng(87392).permutation(
                    mask[inside]
                )
                use = sites.with_columns(pl.Series("soot", mask))
            geom = layers(use, 2, layout, load)
            count = int((geom[:, 3] == 2).sum())
            np.testing.assert_equal(count, 917 * 8 * load)
            host = 1.49 + 0j if control == "clear" else index(wave)
            indices = [host, SOOT]
            if control == "uniform":
                # Global redistribution, including the edges. Preserve
                # occupied volume; lose the individual chemical columns.
                indices = [mix(count / len(geom), host, SOOT)]
                geom[:, 3] = 1
            for i, vec, _ in design(14):
                response = solve(
                    exe, geom, PITCH / 2, wave, indices, vec, "rrc"
                )
                w.writerow(
                    [
                        wave,
                        layout,
                        2,
                        load,
                        "rrc",
                        i,
                        *vec,
                        len(geom),
                        count,
                        *response[:2],
                        None if control == "uniform" else response[2],
                        control,
                    ]
                )
                stream.flush()
            print(wave, layout, load, control, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]), Path(sys.argv[3]))
