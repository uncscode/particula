"""Pack deterministic, coordinate-level CSV archives without external files."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from study import DOWNLOADS

# Enough to refit the panel and particle spectra and rerun all sphere
# calculations, the instrument tests and optionally the dipole calculation.
SOURCES = """
panels traces bands inventory spatial rays cross_sections eels mobility gates
noise mscs sp2_fraction temperature wildfire depth
path_marks path_series extra_bands
anchors sites flaming fig3 site_errors palette collage third
seed_abs seed_albedo cluster
relief_initial relief_high relief_controls sphere_grid sphere_fine offsets_dda
"""
# The extra results include sensitivity calculations and the less successful
# alternatives, in particular those that require the original field images.
RESULTS = """
scores shifts fits weights witness channels negative alternate average
transfer tail optical_score regional alignment variants offsets oxygen
transforms calibration blur common literal regression pockets strict foot_scan
footprints profiles parameters profile_curves stress stress_parameters
stress_curves stress_blank budget densities contrast mimics benchmark
allocation sizes bounds decision effective dda sphere fire_trials fire_mixes
duplicates sp2_size interference joint closure normalization ideal_soot
population examples frontier frontier_examples index_scan index_examples
omissions omission_curves section
path_scan path_examples path_predictions single hold_scan hold_spectrum
thickness diameters albedo_summary size_ranges rings
paper_scores group_cutoffs shuffle condition map_power site_swaps
noise_map noise_min repeat_calibration repeat_test repeat_stress band_joint
guard radial_test gradient paired_radius edge_thresholds projection
flux_checks phase_power majority sphere_compare chamber coating
rival intervene phase_limits oscillators dispersion causal_index
dielectric edge_residual causal prior_indices fitted_indices
selection selection_summary forced relief_summary offset_summary
hopkins hopkins_extra transfer_si contrasts_si drift_si rays_si index_limits
edge_fine witnesses precision sensitivity
seed_bins seed_ratios seed_signals seed_thresholds
peak_weights peak_curves peak_design peak_test peak_gate peak_archive
crossover detection divisors divisor_shifts
cluster_result cluster_od shape_bound charge host_control
host_test neighbor recalibrate agreement site_noise tied triple triple_lines
shared registered paired_optics paired_lines leverage pairs enhancement
"""


def write(data: Path, dest: Path, members: str):
    """Write CSV text verbatim, then compare every byte and the directory."""
    names = sorted(item + ".csv" for item in members.split())
    if len(names) != len(set(names)):
        raise ValueError("Duplicate archive member")
    contents = {name: (data / name).read_bytes() for name in names}
    with ZipFile(dest, "w") as out:
        for name, raw in contents.items():
            entry = ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            out.writestr(
                entry, raw, compress_type=ZIP_DEFLATED, compresslevel=9
            )
    with ZipFile(dest) as saved:
        if saved.namelist() != names:
            raise ValueError("Archive directory mismatch")
        for name, raw in contents.items():
            if saved.read(name) != raw:
                raise ValueError(f"Archive mismatch for {name}")
    print(dest.name, len(names), "tables,", dest.stat().st_size, "bytes")


def main():
    """Require explicit input and keep source and result archives distinct."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--dest", type=Path, default=DOWNLOADS)
    parser.add_argument("--inputs-only", action="store_true")
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    write(args.data, args.dest / "source-data.zip", SOURCES)
    if not args.inputs_only:
        write(args.data, args.dest / "figure-data.zip", RESULTS)


if __name__ == "__main__":
    main()
