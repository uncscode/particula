"""Reconstruct expected evidence independently of manifest-provided paths."""

import errno
import sys
import zlib
from contextlib import suppress
from pathlib import Path

import numpy as np

from particula._citation_guard import unqualified
from particula.execution.analysis_io import load_analysis
from particula.execution.recording import Recorder
from particula.recipes import load_aerosol
from particula.recipes._chamber import ChamberRecorder
from particula.remote._plan import _SUFFIXES
from particula.remote._records import (
    VERSION,
    ComputeError,
    digest,
    directory,
    fingerprint,
    name,
    read,
    regular,
    require,
    write,
)

_ARCHIVE_ERRORS: tuple[type[Exception], ...] = (
    zlib.error,
    NotImplementedError,
    AttributeError,
    IndexError,
    OverflowError,
    RecursionError,
)
# zipfile reports unavailable optional codecs when opening the member.
with suppress(ImportError):
    import lzma

    _ARCHIVE_ERRORS += (lzma.LZMAError,)
if sys.version_info >= (3, 14):
    with suppress(ImportError):
        from compression import zstd

        _ARCHIVE_ERRORS += (zstd.ZstdError,)


def identifiers(run: dict) -> dict:
    return {
        key: run[key]
        for key in ("run_id", "attempt", "request_sha256", "plan_sha256")
    }


def _initial_record(run: dict, work: Path) -> Recorder:
    """Reconstruct the first row from the approved staged bytes only."""
    spec = run["job"]["inputs"]["aerosol"]
    path = work / name(spec["file"])
    require(
        fingerprint(path) == {"bytes": spec["bytes"], "sha256": spec["sha256"]},
        "Changed staged aerosol",
    )
    fields = run["resolved"]["observations"]["fields"]
    initial: Recorder
    if run["resolved"]["schema_version"] == "2":
        initial = ChamberRecorder(
            fields, max_records=1, max_bytes=run["estimates"]["output_bytes"]
        )
    else:
        initial = Recorder(fields, max_records=1)
    initial.record(0.0, load_aerosol(path))
    return initial


def _metadata(run: dict, initial: Recorder) -> dict:
    config = run["resolved"]
    process = config["processes"][0]
    controls = (
        {"processes": config["processes"], "wall_integration": "forward_euler"}
        if config["schema_version"] == "2"
        else {
            "sub_steps": process["sub_steps"],
            "algorithm_mode": process["algorithm_mode"],
        }
    )
    return {
        "schema": "particula-analysis",
        "version": 2,
        "package_version": run["environment"]["versions"]["particula"],
        "time_unit": "s",
        "science": initial.metadata,
        "configuration": config,
        "source_identity": {
            "simulation_sha256": run["scientific_sha256"],
            "aerosol_sha256": config["inputs"]["aerosol"]["sha256"],
        },
        "numerical_settings": {
            **config["integration"],
            **controls,
            "backend": run["backend"],
            "device": "cpu",
        },
    }


class _ArchiveIOError(Exception):
    """Carry a file error past zipfile's OSError-to-bad-ZIP conversion."""

    def __init__(self, error: OSError):
        self.error = error


class _ArchiveReader:
    """Forward seekable reads without buffering the archive in memory."""

    def __init__(self, stream):
        self.stream = stream
        self.seekable = stream.seekable

    def read(self, size=-1):
        try:
            return self.stream.read(size)
        except OSError as error:
            raise _ArchiveIOError(error) from error

    def tell(self):
        try:
            return self.stream.tell()
        except OSError as error:
            raise _ArchiveIOError(error) from error

    def seek(self, offset, whence=0):
        try:
            return self.stream.seek(offset, whence)
        except OSError as error:
            # A truncated ZIP may put the end record before byte zero.
            if error.errno == errno.EINVAL:
                raise ValueError("Invalid ZIP offset") from error
            raise _ArchiveIOError(error) from error


def summary(run: dict, work: Path) -> dict:
    """Check native v2 provenance, sampling, initial values and air volume."""
    try:
        with (work / "history.analysis").open("rb") as stream:
            result = load_analysis(_ArchiveReader(stream))
    except _ArchiveIOError as failure:
        raise failure.error from None
    except OSError as error:
        # BZIP2 reports corrupt ZIP members as an errno-less OSError.
        if error.errno is not None or error.args != ("Invalid data stream",):
            raise
        raise ComputeError("integrity", "Malformed analysis archive") from error
    except _ARCHIVE_ERRORS as error:
        raise ComputeError("integrity", "Malformed analysis archive") from error
    except RuntimeError as error:
        # zipfile uses plain RuntimeError for encryption and missing codecs.
        if not (
            str(error).endswith(
                " is encrypted, password required for extraction"
            )
            or str(error).startswith("Compression requires the (missing) ")
        ):
            raise
        raise ComputeError(
            "integrity", "Unsupported analysis archive"
        ) from error
    initial = _initial_record(run, work)
    # Canonical JSON distinguishes booleans, integers and floats. A legacy
    # reader upgrade also adds source-version fields absent from native v2.
    require(
        digest(result.metadata) == digest(_metadata(run, initial)),
        "Unexpected simulation provenance",
    )
    arrays = result.arrays
    first = initial.arrays()
    obs = run["resolved"]["observations"]
    require(
        arrays.keys() == first.keys()
        and sum(a.nbytes for a in arrays.values())
        == run["estimates"]["output_bytes"]
        and all(a.dtype == np.float64 for a in arrays.values())
        and np.array_equal(arrays["time"], obs["times_s"])
        and bool(np.all(arrays["volume"] == first["volume"]))
        and all(
            np.array_equal(arrays[key][:1], row) for key, row in first.items()
        ),
        "Invalid observations",
    )
    water = {}
    if config_water(run):
        water = _water_inventory(run, arrays)
    return {
        **water,
        "schema_version": VERSION,
        "scientific_sha256": run["scientific_sha256"],
        "observations": len(arrays["time"]),
        "final_time_s": float(arrays["time"][-1]),
    }


def config_water(run: dict) -> bool:
    return (
        run["job"]["kind"] == "recipe"
        and run["resolved"]["processes"][0]["operation"]
        == "condensation.isothermal"
    )


def _water_inventory(run, arrays):
    index = run["resolved"]["processes"][0]["parameters"]["water_gas_index"]
    vapor = arrays["gas_concentration"][:, 0, index] * arrays["volume"][:, 0]
    counts = arrays["particle_population"][:, 0]
    masses = arrays["particle_masses"][:, 0, :, 0]
    require(
        not np.any((counts[0] > 0) & (masses[:-1] == 0)),
        "Populated water bin depleted before the final row",
    )
    total = vapor + np.sum(counts * masses, axis=1)
    require(
        bool(
            np.all(counts == counts[0])
            and np.all(vapor >= 0)
            and np.all(masses >= 0)
            and np.isfinite(total).all()
            and np.allclose(total, total[0], rtol=1e-12, atol=0)
        ),
        "Invalid closed water history",
    )
    return {
        "initial_water_kg": float(total[0]),
        "final_water_kg": float(total[-1]),
    }


def descriptor(run: dict, filename: str) -> dict:
    """Derive trusted metadata from the declared output, never the wire."""
    schema = "private-text"
    if run["job"]["kind"] == "recipe":
        schema = (
            "particula-analysis/v2"
            if filename == "history.analysis"
            else "compute-summary/v1"
        )
    elif run["job"]["kind"] == "analysis":
        schema = "size.histogram/v1"
    elif filename.endswith(_SUFFIXES["binary"]):
        schema = "private-binary"
    return {
        "path": name(filename),
        "schema": schema,
        "purpose": "analysis"
        if "parent" in run
        else "simulation"
        if run["job"]["kind"] == "recipe"
        else "script",
        "source_run_id": run["run_id"],
    }


def manifest(run: dict, work: Path) -> dict:
    """Build from declared names, never from untrusted manifest entries."""
    job = run["job"]
    entries = []
    for filename in job["outputs"]:
        path = regular(directory(work) / name(filename))
        require(path.stat().st_nlink == 1, "Linked output")
        fields = descriptor(run, filename)
        if fields["schema"] == "private-text":
            # The incremental decoder checks split sequences and EOF without
            # materializing an arbitrarily large or newline-free output.
            with path.open(encoding="utf-8") as stream:
                while stream.read(65536):
                    pass
        entries.append({**fields, **fingerprint(path)})
    return {"schema_version": VERSION, **identifiers(run), "files": entries}


def receipt(run: dict, attempt: Path) -> dict:
    return receipt_for_manifest(
        run, fingerprint(attempt / "outputs.json")["sha256"]
    )


def receipt_for_manifest(run: dict, manifest_sha256: str) -> dict:
    """Build the exact receipt for a verified manifest before publication."""
    checks = {"declared_outputs": True}
    if run["job"]["kind"] == "recipe":
        checks.update(provenance=True, observations=True)
    if config_water(run):
        checks["water_inventory"] = True
    if run["job"]["kind"] == "analysis":
        checks["pinned_histogram"] = True
    worker = {}
    if run.get("identity", {}).get("target") == "worker":
        worker = {
            "device": run["device"],
            "gpu": run.get("gpu"),
            "scientific_sha256": run["scientific_sha256"],
        }
    return {
        "schema_version": VERSION,
        **identifiers(run),
        "exit_status": 0,
        "device": "cpu" if run["backend"] == "cpu_native" else None,
        "backend": run["backend"],
        **worker,
        "checks": checks,
        "manifest_sha256": manifest_sha256,
    }


@unqualified
def _verify_histogram(run, attempt):
    import json
    from dataclasses import asdict

    from particula.recipes import run_analysis

    result = run_analysis(
        json.dumps(run["job"]["analysis"]), parent=attempt / "parent.analysis"
    )
    expected = {"schema_version": "1", **asdict(result)}
    require(
        result.sha256 == run["scientific_sha256"]
        and digest(read(attempt / "work" / "histogram.json"))
        == digest(expected),
        "Unexpected registered analysis",
    )


def verify_science(run: dict, attempt: Path) -> None:
    """Check the history or derived product before certifying success."""
    work = attempt / "work"
    if run["job"]["kind"] == "recipe":
        result = summary(run, work)
        if "summary.json" in run["job"]["outputs"]:
            require(
                digest(read(work / "summary.json")) == digest(result),
                "Wrong summary",
            )
    if run["job"]["kind"] == "analysis":
        _verify_histogram(run, attempt)


def verify(run: dict, attempt: Path) -> dict:
    """Recheck the closed outputs and every required success field."""
    try:
        work = directory(attempt / "work")
        expected = manifest(run, work)
        require(
            digest(read(attempt / "outputs.json")) == digest(expected),
            "Incomplete manifest",
        )
        require(
            digest(read(attempt / "receipt.json"))
            == digest(receipt(run, attempt)),
            "Wrong receipt",
        )
        verify_science(run, attempt)
        return expected
    except (
        ValueError,
        KeyError,
        TypeError,
        RecursionError,
        FileNotFoundError,
        NotADirectoryError,
        IsADirectoryError,
    ) as exc:
        raise ComputeError(
            "integrity", "Invalid receipt, manifest or output"
        ) from exc


def copy_record(run: dict, manifest_data: dict, *, fetched: bool) -> dict:
    """Derive expected local locations from verified outputs and attempt IDs."""
    locations = [f"attempts/{run['attempt']}/work"]
    if fetched:
        locations.append(f"copies/{run['attempt']}")
    return {
        "schema_version": VERSION,
        **identifiers(run),
        "retention": "local",
        "expires": None,
        "copies": [
            {"sha256": item["sha256"], "path": f"{folder}/{item['path']}"}
            for folder in locations
            for item in manifest_data["files"]
        ],
    }


def record_copies(
    run: dict, path: Path, manifest_data: dict, *, fetched: bool
) -> dict:
    """Keep a complete snapshot of observed local locations by hash."""
    record = copy_record(run, manifest_data, fetched=fetched)
    write(path / "copies.json", record)
    return record
