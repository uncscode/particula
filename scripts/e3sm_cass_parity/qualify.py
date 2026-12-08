"""Exercise the pinned, two-rank CASS fixture in the EAMxx CPU image."""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml
from particula.data.sources.e3sm import verify_e3sm_inputs

OPTICS = ("aero_tau_sw", "aero_ssa_sw", "aero_g_sw", "aero_tau_lw")
MODES = ("stock", "record", "replay")
STEPS = 4
RANKS = 2


def check_consumers(root: Path) -> None:
    """Compare each consumer argument to the corresponding native SPA record."""
    expected_files = set()
    for step in range(1, STEPS + 1):
        # Start-of-step indices 0 and 3 solve radiation. The provider and
        # probes label the same call with the end-of-step model time.
        timestamp = f"2000-07-24-{61100 + 100 * step}"
        fields = ("nccn", *OPTICS) if (step - 1) % 3 == 0 else ("nccn",)
        all_gids = []
        for rank in range(RANKS):
            stamp = f"{timestamp}-r{rank}"
            with np.load(root / "exchange" / f"spa-{stamp}.npz") as spa:
                gids = spa["gids"]
                all_gids.extend(gids)
                np.testing.assert_equal(spa["dt"], 100)
                for field in fields:
                    reference = spa[field]
                    if field == "nccn":
                        name = f"p3-nccn-{stamp}.bin"
                        shape = (len(gids), 72)
                    else:
                        # SPA stores (column, band, level). RRTMGP consumes
                        # (column, level, band), in one chunk per CASS rank.
                        reference = reference.transpose(0, 2, 1)
                        bands = 16 if field == "aero_tau_lw" else 14
                        shape = (len(gids), 72, bands)
                        name = f"rrtmgp-{field}-{stamp}-col0.bin"
                    expected_files.add(name)
                    np.testing.assert_equal(reference.shape, shape)
                    if not np.isfinite(reference).all() or not reference.any():
                        raise ValueError(f"Invalid SPA reference for {name}")
                    for mode in MODES:
                        capture = root / mode / name
                        values = np.fromfile(capture, dtype=np.float64)
                        np.testing.assert_array_equal(
                            values.reshape(shape),
                            reference,
                            err_msg=str(capture),
                        )
        np.testing.assert_equal(len(all_gids), 100)
        np.testing.assert_equal(len(set(all_gids)), 100)
    for mode in MODES:
        captures = {p.name for p in (root / mode).glob("*.bin")}
        if captures != expected_files:
            raise ValueError(f"Unexpected consumer capture inventory in {mode}")


def qualify(root: Path) -> None:
    """Verify the cache, run native SPA and adapter replay, and check parity."""
    verified = set(verify_e3sm_inputs("/work/inputdata"))
    native_deck = None
    root.mkdir(parents=True, exist_ok=False)
    for mode in MODES:
        case = root / mode
        subprocess.run(  # noqa: S603 - fixed local fixture, no shell
            [
                sys.executable,
                "/src/particula/scripts/eamxx/run_case.py",
                "dp",
                mode,
                str(case),
                "--exchange",
                str(root / "exchange"),
                "--steps",
                str(STEPS),
                "--ranks",
                str(RANKS),
            ],
            check=True,
        )
        deck = yaml.safe_load((case / "input.yaml").read_text())
        physics = deck["eamxx"]["physics"]
        rad = physics["rrtmgp"]
        if rad["do_aerosol_rad"] is not True or rad["rad_frequency"] != 3:
            raise ValueError(f"Incorrect radiation configuration in {case}")
        micro = physics["mac_aero_mic"]
        # Verify that the configured files come from the cache just hashed.
        paths = [
            deck["iop_options"]["iop_file"],
            deck["initial_conditions"]["filename"],
            deck["initial_conditions"]["topography_filename"],
            micro["spa"]["spa_data_file"],
            rad["rrtmgp_coefficients_file_sw"],
            rad["rrtmgp_coefficients_file_lw"],
            rad["rrtmgp_cloud_optics_file_sw"],
            rad["rrtmgp_cloud_optics_file_lw"],
        ]
        if not set(map(Path, paths)) <= verified:
            raise ValueError(f"Unpinned atmosphere input in {case}")
        processes = micro["atm_procs_list"]
        if ("spa" in processes) != (mode != "replay") or (
            "external_aerosol" in processes
        ) != (mode != "stock"):
            raise ValueError(f"Incorrect aerosol process list in {case}")
        # Remove only provider selection before checking all shared settings.
        micro["atm_procs_list"] = [
            p for p in processes if p not in {"spa", "external_aerosol"}
        ]
        micro.pop("external_aerosol", None)
        if mode == "stock":
            native_deck = deck
        elif deck != native_deck:
            raise ValueError(f"CASS settings differ from the SPA run in {case}")
    check_consumers(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Fresh case directory")
    qualify(parser.parse_args().output.resolve())
    print("RRTMGP optics matched on steps 1 and 4. P3 nccn matched on 1–4.")
