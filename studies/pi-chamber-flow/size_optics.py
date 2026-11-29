"""Compare the sizes that carry number, extinction and backscatter at WELAS."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from fit import DATA, WORK
from joint import CASES, Instruments
from scripts.pi_chamber_lidar.data import member


def run(data, out):
    """Partition observed and modeled per-bin counts on identical wet bins."""
    inst = Instruments(data)
    spectra = pd.read_csv(out / "comparison_spectra.csv")
    markers = pd.read_csv(
        member(data, "reference/welas_extinction_reference.csv")
    )
    marker = markers.set_index("case")["welas_mie_extinction_m1"]
    # Use the actual bin edge nearest 8 µm, retaining each recovered bin whole.
    split_um = inst.edges[np.argmin(abs(inst.edges - 8.0))]
    radius_um = inst.d / 2
    bands = {
        "haze": inst.d < 2,
        "small cloud": (inst.d >= 2) & (inst.d < split_um),
        "large cloud": inst.d >= split_um,
    }
    contributions, anchors = [], []
    for i, case in enumerate(CASES):
        frame = spectra.loc[spectra.case == case].sort_values("diameter_um")
        np.testing.assert_allclose(frame.diameter_um, inst.d)
        np.testing.assert_allclose(frame.observed_cm3, inst.obs[i])
        for population in [
            "observed",
            "predicted",
            "earlier",
            "background_source",
        ]:
            number = frame[population + "_cm3"].to_numpy()
            for band, mask in bands.items():
                extinction, backscatter = number[mask] @ inst.areas[mask]
                contributions.append(
                    dict(
                        case=case,
                        population=population,
                        band=band,
                        lower_um=inst.edges[:-1][mask][0],
                        upper_um=inst.edges[1:][mask][-1],
                        number_cm3=number[mask].sum(),
                        extinction_m1=extinction,
                        backscatter_m1_sr1=backscatter,
                    )
                )
        # Text S1 uses effective radius for every counted particle. Compare
        # against the same Q=2 with each bin's own area, and against Mie.
        n = inst.obs[i]
        re = (n @ radius_um**3) / (n @ radius_um**2)
        alpha, beta = n @ inst.areas
        anchors.append(
            dict(
                case=case,
                effective_radius_um=re,
                figure_2b_marker_m1=marker[case],
                effective_radius_q2_m1=2e-6 * np.pi * n.sum() * re**2,
                binned_area_q2_m1=2e-6 * np.pi * (n @ radius_um**2),
                binned_mie_m1=alpha,
                binned_mie_lidar_ratio_sr=alpha / beta,
            )
        )
    pd.DataFrame(contributions).to_csv(out / "size_optics.csv", index=False)
    pd.DataFrame(anchors).to_csv(out / "extinction_anchor.csv", index=False)
    profiles = pd.read_csv(out / "comparison_lidar.csv")
    changes = []
    for loading in ["clean", "polluted"]:
        profiles_for_loading = profiles[profiles.case.str.startswith(loading)]
        for population in [
            "observed",
            "predicted",
            "earlier",
            "background_source",
        ]:
            gates = (
                profiles_for_loading.pivot(
                    index="height_m", columns="case", values=population + "_m2"
                )
                .loc[0.30:0.70]
                .dropna()
            )
            background = gates[loading + "-B"].mean()
            entrained = gates[loading + "-E"].mean()
            changes.append(
                dict(
                    loading=loading,
                    population=population,
                    paired_heights=len(gates),
                    background_mean_m2=background,
                    entrained_mean_m2=entrained,
                    fractional_change=entrained / background - 1,
                )
            )
    pd.DataFrame(changes).to_csv(out / "interior_lidar_change.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=WORK)
    args = parser.parse_args()
    run(args.data, args.out)
