"""Run a pinned EAMxx fixture inside the development image."""

import argparse
import hashlib
import os
import re
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

FIXTURES = {
    "column": "physics_only/shoc_cld_spa_p3_rrtmgp",
    "dp": "dynamics_physics/homme_shoc_cld_spa_p3_rrtmgp_pg2_dp",
}


def parse_options():
    """Select the experiment and verify compatible options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", choices=FIXTURES)
    parser.add_argument(
        "mode",
        choices=(
            "stock",
            "prescribed-aerosol",
            "record",
            "replay",
            "active",
            "plane",
            "device",
            "split",
        ),
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--exchange", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=2)
    parser.add_argument("--number", type=float, default=1e8)
    parser.add_argument("--rate", type=float, default=0.0002)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument(
        "--exchange-physics",
        choices=("chemistry", "water", "wet-optics", "prescribed"),
    )
    parser.add_argument("--pulse", action="store_true")
    parser.add_argument("--nested-probe", action="store_true")
    parser.add_argument("--split-reference", type=Path)
    parser.add_argument("--transport-probes", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--grid-mean-cloud", action="store_true")
    parser.add_argument("--dynamics-only", action="store_true")
    parser.add_argument("--refinement", type=int, default=2)
    parser.add_argument(
        "--split-uptake", choices=("surface", "occupied"), default="surface"
    )
    parser.add_argument(
        "--zero-split-ccn",
        action="store_true",
        help="Fresh split CCN-only suppression control",
    )
    parser.add_argument("--vertical-mixing-seed", type=int)
    parser.add_argument("--trajectory-step", type=float, default=25.0)
    parser.add_argument("--offset", type=float, default=0.5)
    parser.add_argument("--checkpoint-every", type=int)
    parser.add_argument("--restart-from", type=Path)
    parser.add_argument("--restart-step", type=int)
    parser.add_argument("--restart-exchange", type=Path)
    parser.add_argument(
        "--feedback",
        choices=("both", "ccn", "optics", "lw", "sw", "off"),
        default="both",
    )
    args = parser.parse_args()
    validate_split_options(parser, args)
    if args.mode != "split" and args.feedback == "off":
        parser.error("off is a split-mode feedback control")
    if args.nested_probe and (
        not args.transport_probes or args.refinement != 2 or args.offset != 0
    ):
        parser.error(
            "nested probe requires --transport-probes --refinement 2 --offset 0"
        )
    if args.split_reference and (
        not args.transport_probes or args.nested_probe or args.rate != 0
    ):
        parser.error("a split reference requires passive host transport probes")
    if args.transport_probes and (
        args.mode != "plane"
        or not args.pulse
        or args.rate < 0
        or args.restart_from
        or args.number <= 0
    ):
        parser.error(
            "probes require a fresh plane pulse and nonnegative uptake"
        )
    if args.mode == "device" and (args.pulse or args.feedback != "both"):
        parser.error("device mode supports the unpulsed two-way reference")
    if args.restart_from and (args.fixture != "dp" or not args.restart_step):
        parser.error("restart requires a DP checkpoint and step")
    if (args.mode == "plane" or args.pulse) and args.fixture != "dp":
        parser.error("the periodic plane and pulse require the DP fixture")
    return args


def validate_split_options(parser, args):
    """Check release, feedback and mixing settings for split runs."""
    if args.exchange_physics and (
        args.mode != "split"
        or args.zero_split_ccn
        or args.split_uptake != "surface"
    ):
        parser.error(
            "extended exchange requires split mode with surface uptake"
        )
    if args.zero_split_ccn and (
        args.mode != "split" or args.feedback != "both" or args.restart_from
    ):
        parser.error(
            "zero-split-ccn requires a fresh split run with optical feedback"
        )
    if args.vertical_mixing_seed is not None and (
        args.mode != "split" or not 0 <= args.vertical_mixing_seed < 2**31
    ):
        parser.error(
            "vertical mixing needs split mode and a nonnegative 32-bit seed"
        )
    if args.mode == "split" and (
        args.fixture != "dp"
        or args.refinement < 1
        or args.trajectory_step <= 0
        or args.rate < 0
        or args.number < 0
        or args.pulse
        or args.feedback not in ("both", "off")
    ):
        parser.error(
            "split requires DP, its built-in release and both/off feedback"
        )


def stage_plane_checkpoint(
    source_case, requested_dir, destination, timestamp, mode
):
    """Bind the fine state to the parent case that wrote the global restart."""
    match = re.search(
        r"^\s*exchange_directory: (.+)$",
        (source_case / "input.yaml").read_text(),
        re.MULTILINE,
    )
    if not match:
        raise ValueError(
            "parent case is missing its Particula checkpoint directory"
        )
    name = f"{mode}-{timestamp}.npz"
    registered = Path(match[1].strip()) / name
    selected = (requested_dir / name).resolve() if requested_dir else registered
    if registered.resolve() != selected.resolve():
        with registered.open("rb") as expected, selected.open("rb") as actual:
            if (
                hashlib.file_digest(expected, "sha256").digest()
                != hashlib.file_digest(actual, "sha256").digest()
            ):
                raise ValueError(
                    "fine checkpoint differs from the parent EAMxx run"
                )
    if not selected.is_file():
        raise ValueError(f"missing paired Particula checkpoint {selected}")
    staged = destination / name
    if selected.resolve() != staged.resolve():
        staged.symlink_to(selected)


def stage_restart(args, inputs, outputs, case, exchange):
    """Rebind both saved states at the same exchange time."""
    time = datetime(2000, 7, 24) + timedelta(
        seconds=61100 + args.restart_step * 100
    )
    seconds = time.hour * 3600 + time.minute * 60 + time.second
    ts = f"{time:%Y-%m-%d}-{seconds:05d}"
    inputs = inputs.replace(
        "run_t0: 2000-07-24-61100",
        f"case_t0: 2000-07-24-61100\n  run_t0: {ts}",
    )
    src = args.restart_from.resolve()
    restart_files = list(src.glob(f"*.r.*{ts}.nc"))
    if len(restart_files) != 1:
        raise ValueError(f"expected one EAMxx restart at {ts} in {src}")
    names = []
    # Standalone EAMxx uses the current MPI size in its filename lookup.
    # Each underlying restart is one global NetCDF file.
    for source in [*restart_files, *src.glob(f"*.rhist.*{ts}.nc")]:
        name = re.sub(r"\.np\d+\.", f".np{args.ranks}.", source.name)
        (case / name).symlink_to(source)
        names.append(name)
    (case / "rpointer.atm").write_text("\n".join(names) + "\n")
    if args.mode in ("plane", "split"):
        stage_plane_checkpoint(
            src, args.restart_exchange, exchange, ts, args.mode
        )
    inputs = inputs.replace(
        "vertical_coordinate_filename: IC_FILE",
        "vertical_coordinate_filename: /work/inputdata/atm/scream/init/"
        "screami_unit_tests_ne2np4L72_20260813.nc",
    )
    outputs = outputs.replace(
        "output_control:",
        "restart:\n  force_new_file: true\noutput_control:",
    )
    return inputs, outputs


def configure_process(inputs, args, exchange):
    """Register the external aerosol process and selected provider."""
    replacement = (
        "spa,external_aerosol" if args.mode == "record" else "external_aerosol"
    )
    inputs = inputs.replace(",spa,p3]", f",{replacement},p3]")
    indent = re.search(r"^( +)spa:", inputs, flags=re.MULTILINE)[1]
    if args.mode == "prescribed-aerosol":
        settings = [
            "external_aerosol:",
            "  py_module_name: scripts.eamxx.prescribed_aerosol",
            "  py_module_path: /src/particula",
        ]
    else:
        settings = particula_fields(args) + particula_options(args, exchange)
    if args.vertical_mixing_seed is not None:
        inputs, matches = re.subn(
            r"^( +)shoc:$",
            r"\g<0>\n\1  export_mix_dz: true",
            inputs,
            flags=re.MULTILINE,
        )
        if matches != 1:
            raise ValueError("expected one SHOC process in the split fixture")
    inputs = inputs.replace(
        indent + "spa:",
        "\n".join(indent + s for s in settings) + "\n" + indent + "spa:",
    )
    return inputs


def particula_fields(args):
    """Declare only the host fields consumed by the selected Particula mode."""
    settings = [
        "external_aerosol:",
        "  py_module_name: particula.coupling.eamxx_provider",
        "  py_module_path: /src/particula",
        "  turbulent_carriers: " + ("false" if args.dynamics_only else "true"),
    ]
    if args.mode == "record":
        settings.append("  observe_feedback: true")
    if args.mode in ("active", "device", "plane", "split"):
        settings.append("  thermodynamics: true")
        if args.mode == "split":
            gases = ["particula_vapor"]
            diagnostics = ["particula_mass"]
            if args.exchange_physics:
                gases.insert(0, "particula_precursor")
                settings.append("  read_tracers: true")
                if args.exchange_physics != "chemistry":
                    settings.extend(
                        [
                            "  water_heat_exchange: true",
                            "  plane_cell_area_m2: 2.5e7",
                        ]
                    )
                    diagnostics.append("particula_water")
            settings.extend(
                [
                    "  number_diagnostics: [particula_num]",
                    "  mass_diagnostics: [" + ", ".join(diagnostics) + "]",
                    "  mass_tracers: [" + ", ".join(gases) + "]",
                    "  pressure_motion: true",
                ]
            )
        else:
            settings.extend(
                [
                    "  number_tracers: [particula_num]",
                    "  mass_tracers: [particula_mass, particula_vapor]",
                ]
            )
    if args.mode in ("plane", "split"):
        settings.extend(["  winds: true", "  restore_state: true"])
    if args.mode == "device":
        settings.append("  device_views: true")
    if args.vertical_mixing_seed is not None:
        settings.append("  vertical_mixing: true")
    return settings


def particula_options(args, exchange):
    """Build provider-private options passed through the host unchanged."""
    module = (
        "scripts.eamxx.transport_probes"
        if args.transport_probes
        else "particula.coupling.eamxx"
    )
    if args.mode == "split":
        module = (
            "scripts.eamxx.ccn_control"
            if args.zero_split_ccn
            else "particula.coupling.eamxx_split"
        )
    if args.exchange_physics:
        module = (
            "scripts.eamxx.prescribed_water"
            if args.exchange_physics == "prescribed"
            else "particula.coupling.eamxx_reactive"
        )
    settings = [
        "  provider_options:",
        f"    mode: {args.mode}",
        f"    implementation: {module}"
        + ("_device" if args.mode == "device" else ""),
        f"    feedback: {args.feedback}",
        f"    exchange_directory: {exchange}",
        "    coefficient_directory: /work/inputdata/atm/scream/init",
        f"    uptake_rate: {args.rate:.15e}",
        f"    refinement: {args.refinement}",
        f"    offset: {args.offset:.8f}",
    ]
    if args.mode == "split":
        settings += [
            f"    seed_number_per_kg: {args.number:.15e}",
            f"    trajectory_step: {args.trajectory_step:.15e}",
            f"    split_uptake: {args.split_uptake}",
        ]
    if args.vertical_mixing_seed is not None:
        settings.append(
            f"    vertical_mixing_seed: {args.vertical_mixing_seed}"
        )
    if args.exchange_physics:
        settings.append(f"    exchange_physics: {args.exchange_physics}")
    if args.pulse:
        settings.append("    pulse_time: 2000-07-24-61200")
    return settings


def configure_outputs(args, inputs, outputs):
    """Register initial tracer fields and qualification diagnostics."""
    if args.mode in ("active", "plane", "device", "split"):
        # One 100 nm dry-radius seed weighs 4*pi/3*r^3*rho kg.
        material = args.number * 6.283185307179586e-18
        seeds = {
            "particula_num": args.number,
            "particula_mass": material,
            "particula_vapor": material,
        }
        overrides = (
            {"particula_vapor": 6.283185307179586e-10}
            if args.mode == "split"
            else seeds
        )
        if args.exchange_physics:
            overrides.update(
                particula_precursor=6.283185307179586e-10, particula_vapor=0.0
            )
            seeds["particula_precursor"] = 0.0
            if args.exchange_physics != "chemistry":
                seeds["particula_water"] = 0.0
        for field, value in overrides.items():
            inputs = inputs.replace(
                "    overrides:", f"    overrides:\n      {field}: {value:.16e}"
            )
        outputs = re.sub(
            r"^( +)- nccn$",
            lambda m: m[0] + "".join(f"\n{m[1]}- {s}" for s in seeds),
            outputs,
            flags=re.MULTILINE,
        )
    if args.exchange_physics == "prescribed":
        for process in ("external_aerosol", "p3"):
            inputs = re.sub(
                r"^( +)" + process + r":$",
                r"\g<0>\n\1  compute_tendencies: [qv,T_mid]",
                inputs,
                flags=re.MULTILINE,
            )
        outputs = outputs.replace(
            "averaging_type:",
            "floating_point_precision: double\naveraging_type:",
        )
        outputs = outputs.replace(
            "      - nccn",
            "      - nccn\n"
            + "\n".join(
                "      - " + proc + "_" + field + "_tend"
                for proc in ("p3", "external_aerosol")
                for field in ("qv", "T_mid")
            ),
        )
    return inputs, outputs


def main():
    """Stage an isolated input deck and execute the atmosphere."""
    args = parse_options()
    build = Path(os.getenv("EAMXX_BUILD", "/work/build-cpu"))
    fixture = build / "tests/multi-process" / FIXTURES[args.fixture]
    case = args.output.resolve()
    case.mkdir(parents=True, exist_ok=False)
    exchange = args.exchange.resolve()
    exchange.mkdir(parents=True, exist_ok=True)
    inputs = (fixture / "input.yaml").read_text()
    outputs = (
        (fixture / "output.yaml")
        .read_text()
        .replace("frequency: 2", "frequency: 1")
    )
    inputs = re.sub(
        r"number_of_steps: \d+", f"number_of_steps: {args.steps}", inputs
    )
    if args.checkpoint_every:
        inputs = inputs.replace(
            "scorpio:\n",
            "scorpio:\n  model_restart:\n    output_control:\n"
            f"      frequency: {args.checkpoint_every}\n"
            "      frequency_units: nsteps\n",
        )
    if args.restart_from:
        inputs, outputs = stage_restart(args, inputs, outputs, case, exchange)
    if args.fixture == "dp":
        (case / "namelist.nl").symlink_to(fixture / "namelist.nl")
        inputs = inputs.replace(
            "do_aerosol_rad: false",
            "do_aerosol_rad: true\n      fixed_solar_zenith_angle: 0.65",
        )
    if args.grid_mean_cloud:
        inputs = inputs.replace(
            "column_chunk_size: 123",
            "do_subcol_sampling: false\n"
            + ("      " if args.fixture == "dp" else "    ")
            + "column_chunk_size: 123",
        )
    if args.mode != "stock":
        inputs = configure_process(inputs, args, exchange)
    inputs, outputs = configure_outputs(args, inputs, outputs)
    (case / "input.yaml").write_text(inputs)
    (case / "output.yaml").write_text(outputs)
    env = os.environ | {
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONPATH": (
            "/src/particula:/opt/particula-env/lib/python3.12/site-packages"
        ),
        "HOME": str(case),
    }
    env["EAMXX_SPLIT_REFERENCE"] = (
        str(args.split_reference.resolve()) if args.split_reference else ""
    )
    env["EAMXX_NESTED_PROBE"] = "1" if args.nested_probe else "0"
    if args.trace:
        env["EAMXX_PARTICULA_TRACE"] = str(case)
    with (case / "run.log").open("w") as log:
        subprocess.run(  # noqa: S603 - fixed local MPI fixture
            [
                "/usr/bin/mpirun",
                "--allow-run-as-root",
                "--oversubscribe",
                "-n",
                str(args.ranks),
                str(fixture / fixture.name),
                "--use-colour",
                "no",
            ],
            cwd=case,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


if __name__ == "__main__":
    main()
