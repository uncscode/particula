"""Replay the full-paper analysis using compact, local inputs only."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from study import check_import, unpack


def analyze(folder, exe=None):
    """Run the image tests before the material and geometry alternatives."""
    import causal
    import cluster
    import coating
    import contrast_check
    import control
    import crossover
    import dispersion
    import dissipation
    import divisor
    import enhancement
    import extra_band
    import geometry
    import gradient
    import guard
    import host_test
    import instrument
    import joint
    import leverage
    import map_noise
    import map_power
    import normalizer
    import offset
    import pair_test
    import paired_optics
    import paper_scores
    import precision
    import radius_test
    import recalibrate
    import repeat
    import rival
    import screen
    import seeds
    import selection
    import shape_limit
    import spatial
    import sphere_grid
    import triple
    import visibility
    import witnesses

    paper_scores.main(folder)
    divisor.main(folder)
    stats = spatial.experiment(folder)
    map_power.main(folder, stats)
    for module in [
        map_noise,
        repeat,
        joint,
        guard,
        radius_test,
        gradient,
        pair_test,
        visibility,
        crossover,
        normalizer,
        extra_band,
        dissipation,
        coating,
        rival,
        dispersion,
        causal,
        witnesses,
        seeds,
        instrument,
        precision,
        screen,
        geometry,
    ]:
        print(module.__name__, flush=True)
        module.main(folder)
    sphere_grid.compare(folder)
    offset.aggregate(folder)
    selection.main(folder, folder)
    if exe:
        with TemporaryDirectory() as td:
            target = Path(td) / "cluster.csv"
            cluster.run(exe.resolve(), folder, target)
            (folder / "cluster.csv").write_bytes(target.read_bytes())
    shape_limit.main(folder)
    control.main(folder)
    for module in [
        recalibrate,
        leverage,
        host_test,
        triple,
        contrast_check,
        paired_optics,
        enhancement,
    ]:
        print(module.__name__, flush=True)
        module.main(folder)


def finer(order, first):
    """Split the 26-direction calculation into shared and added directions."""
    for w in [450, 870]:
        for layout in ["middle", "split"]:
            yield w, layout, 4, 2, order, first, "rrc"


def dipoles(exe, folder):
    """Regenerate the synthetic dipole inputs in a fresh directory."""
    import offset
    import polars as pl
    import relief
    import relief_check
    import sphere_grid

    relief.run(exe, folder, folder / "relief_initial.csv", relief.primary())
    with TemporaryDirectory() as td:
        pieces = []
        for order, first in [(14, 0), (26, 14)]:
            part = Path(td) / f"{order}.csv"
            relief.run(exe, folder, part, finer(order, first))
            pieces.append(pl.read_csv(part))
        pl.concat(pieces).write_csv(folder / "relief_high.csv")
    relief_check.run(exe, folder, folder / "relief_controls.csv")
    sphere_grid.control(exe, folder / "sphere_grid.csv")
    sphere_grid.control(exe, folder / "sphere_fine.csv", fine=True)
    offset.run(exe, folder)


def main():
    """Select a calculation and keep optional external solves explicit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--adda", type=Path)
    parser.add_argument("--prepared", action="store_true")
    args = parser.parse_args()
    check_import()
    folder = args.out
    folder.mkdir(exist_ok=True, parents=True)
    if not args.prepared:
        unpack(folder, ["source-data.zip"])
    if args.adda:
        names = [
            "relief_initial",
            "relief_high",
            "relief_controls",
            "sphere_grid",
            "sphere_fine",
            "offsets_dda",
        ]
        with TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "flaming.csv").write_bytes(
                (folder / "flaming.csv").read_bytes()
            )
            dipoles(args.adda.resolve(), tmp)
            for name in names:
                csv = name + ".csv"
                (folder / csv).write_bytes((tmp / csv).read_bytes())
    analyze(folder, args.adda)


if __name__ == "__main__":
    main()
