"""Validate immutable snapshots in a disposable resource-limited interpreter."""

import io
import json
import struct
import subprocess
import sys
import zipfile
import zlib
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from particula.recipes import expand_sweep, load_aerosol, resolve_simulation
from particula.recipes._validation import _document, _integer, _keys
from particula.recipes.analysis import _MAX_BYTES as _PARENT_BYTES
from particula.recipes.analysis import _request
from particula.recipes.registry import ISOTHERMAL
from particula.recipes.simulation import _validate
from particula.recipes.sweep import _apply_row
from particula.remote._admission.contract import (
    LIMITS,
    MIB,
    PROCESSES,
)
from particula.remote._plan import _public
from particula.remote._records import digest, require

# Allow row buffers, stacked arrays, copies and serialization to overlap.
_HISTORY_COPIES = 5
# A parent is unavailable to the offline planner. Allow for the maximum
# snapshot and decoder buffer (also covers the bounded read transient),
# decoded history and 1 MiB of histogram workspace.
_HISTOGRAM_BYTES = (
    2 * _PARENT_BYTES + _HISTORY_COPIES * LIMITS["output_bytes"] + MIB
)

# Apply limits before importing Particula or consuming any submitted data.
_BOOT = """
import resource, sys
resource.setrlimit(resource.RLIMIT_AS, (1536 << 20,)*2)
resource.setrlimit(resource.RLIMIT_CPU, (8, 8))
resource.setrlimit(resource.RLIMIT_FSIZE, (65536,)*2)
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
sys.path.insert(0, sys.argv[1])
from particula.remote._admission.parser import _parse
import json
print(json.dumps(_parse(sys.argv[2]), allow_nan=False))
"""


def inspect_bytes(kind, data, aerosol=None):
    """Return estimates without exposing parser diagnostics."""
    require(sys.platform == "linux", "Requires Linux", "unsupported")
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "source").write_bytes(data)
        if aerosol is not None:
            (root / "input").write_bytes(aerosol)
        try:
            result = subprocess.run(  # noqa: S603
                [
                    sys.executable,
                    "-I",
                    "-B",
                    "-c",
                    _BOOT,
                    str(Path(__file__).resolve().parents[3]),
                    kind,
                ],
                cwd=root,
                env={
                    "OPENBLAS_NUM_THREADS": "1",
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "HOME": directory,
                },
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=15,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise ValueError("Parser timeout") from error
        require(
            result.returncode == 0 and len(result.stdout) <= 65536,
            "Invalid or over-budget scientific input",
        )
        return json.loads(result.stdout)


def _archive(data):
    """Check the writer's simple ZIP profile before the Recipes reader.

    ZipExtFile can truncate decoded bytes at a declared size. Require the
    actual raw stream to end there, including for forged size declarations.
    """
    count = LIMITS["members"]
    names = {"manifest.json", *(f"arrays/{i}.npy" for i in range(count - 1))}
    # Check the complete fixed-size directory budget before ZipFile builds
    # an entry list, even if a writer understates the member count.
    length = count * 46 + sum(map(len, names))
    offset = len(data) - 22 - length
    require(
        len(data) <= LIMITS["aerosol_bytes"]
        and offset >= 0
        and struct.unpack("<4s4H2IH", data[-22:])
        == (b"PK\x05\x06", 0, 0, count, count, length, offset, 0),
        "Unexpected directory",
    )
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries = archive.infolist()
        require(
            len(entries) == count
            and not archive.comment
            and {e.orig_filename for e in entries} == names
            and sum(e.file_size for e in entries) <= LIMITS["expanded_bytes"],
            "Invalid members",
        )
        offset = 0
        for entry in entries:
            size = entry.file_size
            require(
                entry.header_offset == offset
                and not entry.flag_bits
                and not entry.extra
                and not entry.comment
                and struct.unpack_from("<IIIHH", data, offset + 14)
                == (
                    entry.CRC,
                    entry.compress_size,
                    size,
                    len(entry.filename),
                    0,
                ),
                "Unexpected header",
            )
            start = offset + 30 + len(entry.filename)
            offset = start + entry.compress_size
            if entry.compress_type == zipfile.ZIP_DEFLATED:
                decoder = zlib.decompressobj(-15)
                raw = decoder.decompress(data[start:offset], size + 1)
                require(
                    len(raw) == size
                    and decoder.eof
                    and not decoder.unused_data,
                    "Invalid expansion",
                )
            else:
                require(
                    entry.compress_type == zipfile.ZIP_STORED
                    and entry.compress_size == size,
                    "Unsupported encoding",
                )
        require(offset == archive.start_dir, "Unexpected archive data")


def _check_process(config):
    process = config["processes"][0]
    require(
        process["operation"] in PROCESSES and process["version"] == "1",
        "Unsupported operation",
    )
    if process["operation"] == ISOTHERMAL:
        require(
            {
                "particle_masses",
                "particle_population",
                "volume",
                "gas_concentration",
            }
            <= set(config["observations"]["fields"]),
            "Record both water phases, counts and volume",
        )
    for gas in process["parameters"].get("gas_names", ()):
        _public(gas)


def _bounds(config, indices):
    _check_process(config)
    steps = config["integration"]["steps"] * config["processes"][0]["sub_steps"]
    require(
        steps <= LIMITS["substeps"] and len(indices) + 1 <= LIMITS["rows"],
        "Case exceeds budget",
    )


def _document_check(kind, data):
    source = _document(data.decode("utf8"), kind)
    if kind == "simulation":
        _bounds(*_validate(source))
        return
    _keys(
        source, "sweep", ("kind", "schema_version", "root_seed", "rows", "base")
    )
    rows = source["rows"]
    require(
        kind == source["kind"] == "sweep"
        and source["schema_version"] == "1"
        and isinstance(rows, list)
        and 1 <= len(rows) <= LIMITS["cases"],
        "Invalid matrix",
    )
    _integer(source["root_seed"], "root_seed", 2**32 - 1, minimum=0)
    # Rows replace both integration settings. Validate the entire template
    # but charge work and recorded rows only for the expanded cases.
    base, _ = _validate(deepcopy(source["base"]))
    _check_process(base)
    seen = set()
    for index, row in enumerate(rows):
        config, indices, case = _apply_row(source["base"], row, index)
        _bounds(config, indices)
        require(case not in seen, "Duplicate case")
        seen.add(case)


def _case(data, case_id=None):
    resolved = resolve_simulation(data, aerosol="input")
    config = json.loads(resolved.canonical_json)
    _check_process(config)
    obs = config["observations"]
    pairs = resolved.slot_pair_steps // resolved.total_substeps
    return {
        "case_id": case_id or resolved.sha256,
        "operation": config["processes"][0]["operation"],
        "scientific_sha256": resolved.sha256,
        "fields": obs["fields"],
        "rows": len(obs["times_s"]),
        "substeps": resolved.total_substeps,
        "pair_steps": resolved.slot_pair_steps,
        "output_bytes": resolved.output_bytes,
        # Allow for state copies, retained history and 16 dense fp64 matrices.
        "memory_bytes": 8 * resolved.state_bytes
        + _HISTORY_COPIES * resolved.output_bytes
        + 128 * pairs,
    }


def _check_aerosol(path, data):
    _archive(data)
    for gas in load_aerosol(path).gas.name:
        _public(gas)


def _parse(kind):
    data = Path("source").read_bytes()
    if kind == "analysis":
        request = _request(data.decode("utf8"))
        identity = digest(request)
        return [
            {
                "case_id": identity,
                "scientific_sha256": identity,
                "parent_sha256": request["parent_sha256"],
                "time_row": request["time_row"],
                "rows": len(request["radius_edges"]) - 1,
                "memory_bytes": _HISTOGRAM_BYTES,
                "output_bytes": len(request["radius_edges"]) * 16,
            }
        ]
    if kind == "aerosol":
        _check_aerosol("source", data)
        return []
    _document_check(kind, data)
    if not Path("input").exists():
        return []
    _check_aerosol("input", Path("input").read_bytes())
    if kind == "simulation":
        return [_case(data)]
    sweep = expand_sweep(
        data,
        aerosol="input",
        max_cases=LIMITS["cases"],
        max_output_bytes=LIMITS["output_bytes"],
    )
    return [_case(case.recipe_json, case.case_id) for case in sweep.cases]


def estimate(job, content, isolated=False):
    """Resolve all cases and apply aggregate service and requested budgets."""
    cases = inspect_bytes(
        job["recipe"]["type"], content["recipe"], content.get("aerosol")
    )
    if job["kind"] == "analysis":
        require(
            cases[0]["parent_sha256"] == job["parent"]["sha256"],
            "Analysis parent digest differs from job",
        )
    for key in ("substeps", "pair_steps", "rows", "output_bytes"):
        require(
            sum(case.get(key, 0) for case in cases) <= LIMITS[key],
            "Aggregate budget exceeded",
            "quota",
        )
    require(
        sum(case["memory_bytes"] for case in cases)
        <= job["resources"]["memory_mib"] * MIB,
        "Working memory exceeds request",
        "quota",
    )
    if not isolated:
        # Keep the rehearsal case and marker contract unchanged.
        for case in cases:
            case.pop("operation", None)
    return cases
