# %% INCA, 804 nm: a same-second aircraft comparison near 228 K.
import argparse
import csv
import gzip
import hashlib
import io
from pathlib import Path
import zipfile

import numpy as np
from scipy.special import ndtri
from particula.optics import get_mie_efficiencies

ROOT = Path(__file__).resolve().parent
SOURCE_SHA = "e71b9d22c1d88cae702e14af4aadf8a27ae79e0565bac3978a362cc50ee0ee18"
# 1-based positions listed by DLR, README (14 October 2014), pp. 5–6.
FIELDS = {
    "time_hhmmss": 1,
    "date_ddmmyy": 2,
    "temperature_K": 8,
    "np_ext_km_inv": 26,
    "np_g": 27,
    "pms_ext_km_inv": 38,
    "pms_iwc_g_m3": 39,
    "pms_deff_um": 41,
    "cvi_n_cm3": 45,
    "cvi_iwc_g_m3": 49,
    "pms_n_cm3": 54,
    "pms_iwc_5_60_g_m3": 57,
}
RHO = 917.0
t = np.log(0.804 / 0.800) / np.log(0.810 / 0.800)
ICE = complex(
    np.interp(t, [0, 1], [1.3049, 1.3047]),
    np.exp(np.interp(t, [0, 1], np.log([1.34e-7, 1.40e-7]))),
)


def extract(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SOURCE_SHA
    rows = []
    with zipfile.ZipFile(path) as archive:
        for side, name in [
            (0, "DATA_South_LaMP.txt"),
            (1, "DATA_North_LAMP.txt"),
        ]:
            a = np.loadtxt(archive.open("LaMP/" + name))
            a = a[:, np.array(list(FIELDS.values())) - 1]
            time, date, T, ext, g, pms_ext, iwc, deff, _, _, num, _ = a.T
            good = (
                (abs(T - 228) <= 0.5)
                & (ext > 0.05)
                & (g > 0)
                & (g < 1)
                & (pms_ext > 0)
                & (iwc > 0)
                & (deff > 0)
                & (num > 0)
            )
            rows.append(np.column_stack((np.full(good.sum(), side), a[good])))
    stream = io.StringIO()
    np.savetxt(
        stream,
        np.vstack(rows),
        delimiter=",",
        fmt="%.9g",
        header=",".join(["hemisphere_north", *FIELDS]),
        comments="",
    )
    (ROOT / "paired.csv").write_bytes(stream.getvalue().encode())
    (ROOT / "paired.csv.gz").write_bytes(
        gzip.compress(stream.getvalue().encode(), mtime=0)
    )


def sphere_g(effective_diameter_um, sigma=1.0, points=64):
    # Quantiles of the area-weighted number distribution. Lognormal median
    # by projected area = D_eff exp(-ln(sigma)^2/2).
    spread = np.log(sigma)
    diam = effective_diameter_um * np.exp(
        -0.5 * spread**2 + spread * ndtri((np.arange(points) + 0.5) / points)
    )
    mie = get_mie_efficiencies(diam * 0.5e-6, 804e-9, ICE)
    return np.average(mie.asymmetry, weights=mie.scattering)


def test():
    a = np.genfromtxt(ROOT / "paired.csv.gz", delimiter=",", names=True)
    size = a["pms_deff_um"]
    concentration = a["pms_n_cm3"] * 1e6
    iwc = a["pms_iwc_g_m3"] * 1e-3
    ext = a["np_ext_km_inv"]
    predicted = 1e3 * 3 * iwc / (RHO * size * 1e-6)
    mass_diam = (6 * iwc / (np.pi * RHO * concentration)) ** (1 / 3)
    mono_ext = 1e3 * 2 * np.pi / 4 * mass_diam**2 * concentration
    focus = (
        (a["date_ddmmyy"] == 230300)
        & (a["time_hhmmss"] >= 150700)
        & (a["time_hhmmss"] <= 152500)
    )
    south = a["hemisphere_north"] == 0
    groups = [
        ("Mar23 segment", focus),
        ("Southern campaign", south),
        ("Northern campaign", ~south),
        ("Combined", np.full(len(a), True)),
    ]
    for hemisphere, date in sorted(
        set(zip(a["hemisphere_north"], a["date_ddmmyy"]))
    ):
        groups.append(
            (
                f"{'N' if hemisphere else 'S'} {int(date):06d}",
                (a["hemisphere_north"] == hemisphere)
                & (a["date_ddmmyy"] == date),
            )
        )
    with (ROOT / "summaries.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "group",
                "seconds",
                "dates",
                "median_T_K",
                "median_PMS_IWC_mg_m3",
                "median_PMS_n_cm3",
                "median_PMS_Deff_um",
                "median_NP_ext_km_inv",
                "median_area_based_ext_km_inv",
                "median_mass_and_number_ext_km_inv",
                "median_area_based_to_NP_ext",
                "IQR25_area_ratio",
                "IQR75_area_ratio",
                "median_mono_to_NP_ext",
                "median_NP_g",
                "median_D_sphere_g",
                "median_D_lognormal_g_gsd1p3",
                "median_bias_in_ext_km_inv",
            ]
        )
        for name, m in groups:
            d = np.median(size[m])
            ratio = predicted[m] / ext[m]
            writer.writerow(
                [
                    name,
                    m.sum(),
                    len(set(a["date_ddmmyy"][m])),
                    *[
                        f"{x:.7g}"
                        for x in [
                            np.median(a["temperature_K"][m]),
                            np.median(iwc[m]) * 1e6,
                            np.median(concentration[m]) * 1e-6,
                            d,
                            np.median(ext[m]),
                            np.median(predicted[m]),
                            np.median(mono_ext[m]),
                            np.median(ratio),
                            *np.quantile(ratio, [0.25, 0.75]),
                            np.median(mono_ext[m] / ext[m]),
                            np.median(a["np_g"][m]),
                            sphere_g(d),
                            sphere_g(d, 1.3),
                            np.median(predicted[m] - ext[m]),
                        ]
                    ],
                ]
            )
    with (ROOT / "flight-legs.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "leg",
                "N_cm3",
                "N_SD",
                "iwc_mg_m3",
                "iwc_SD",
                "D_um",
                "D_SD",
                "NP_ext_km_inv",
                "ext_SD",
                "g",
                "g_SD",
                "box_tau",
                "box_tau_SD",
                "box_T_K",
                "box_T_SD",
                "mass_area_ext_km_inv",
                "sphere_g",
                "GSD1p3_g",
            ]
        )
        for row in [
            [
                1,
                0.8,
                0.7,
                5,
                3,
                55,
                35,
                0.25,
                0.12,
                0.771,
                0.006,
                0.5,
                0.3,
                230.1,
                9.5,
            ],
            [
                2,
                2.1,
                1.5,
                11,
                7,
                34,
                12,
                0.50,
                0.30,
                0.786,
                0.004,
                1.2,
                0.4,
                220.4,
                8.5,
            ],
            [
                3,
                3.9,
                2.9,
                20,
                10,
                47,
                20,
                1.10,
                0.70,
                0.773,
                0.005,
                0.7,
                0.2,
                227.9,
                8.4,
            ],
        ]:
            _, _, _, w, _, d, *other = row
            writer.writerow(
                [*row, 3e3 * w / (RHO * d), sphere_g(d), sphere_g(d, 1.3)]
            )
    # Alternate independent mass channel has an aerodynamic 5–60 µm cut.
    # Only compare mass to the size probes' matched interval, not to total optical extinction.
    cv = a["cvi_iwc_g_m3"]
    pms_band = a["pms_iwc_5_60_g_m3"]
    m = focus & (cv > 0) & (cv < 0.03) & (pms_band > 0)
    with (ROOT / "cvi.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "positive_matched_seconds",
                "median_CVI_mg_m3",
                "median_PMS_5_60_mg_m3",
                "median_PMS_total_mg_m3",
                "median_fraction_PMS_mass_in_5_60",
                "median_CVI_over_PMS_5_60",
            ]
        )
        w.writerow(
            [
                m.sum(),
                *map(
                    float,
                    [
                        np.median(cv[m]) * 1000,
                        np.median(pms_band[m]) * 1000,
                        np.median(iwc[m]) * 1e6,
                        np.median(pms_band[m] / (iwc[m] * 1000)),
                        np.median(cv[m] / pms_band[m]),
                    ],
                ),
            ]
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--extract", type=Path, help="Path to the original DLR LaMP ZIP"
    )
    p.add_argument("--extract-only", type=Path, help="Prepare both CSV inputs without running the analysis")
    args = p.parse_args()
    if args.extract_only:
        extract(args.extract_only)
        raise SystemExit(0)
    if args.extract:
        extract(args.extract)
    test()
