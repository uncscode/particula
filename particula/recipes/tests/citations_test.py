"""Accepted local recipe evidence, archive binding and offline sweep replay."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from uuid import UUID
from zipfile import ZipFile

import numpy as np
import pytest

from particula import citations
from particula.citations import _collection, _runs
from particula.execution import _cpu_citations, analysis_io
from particula.execution.analysis_io import AnalysisResult, load_analysis
from particula.execution.archive import write_archive
from particula.recipes import (
    _citations,
    expand_sweep,
    resolve_simulation,
    run_simulation,
    save_aerosol,
    simulation,
)
from particula.recipes.tests.isothermal_test import WATER, water_box
from particula.recipes.tests.simulation_test import RECIPE
from particula.recipes.tests.sweep_test import MATRIX, brownian


@pytest.mark.parametrize("water", [False, True])
def test_resolution_inside_collection(water, binding, monkeypatch):
    """Both resolution entry points still call the masked scientific checks."""
    if water:
        save_aerosol(water_box(), binding)
    recipe, matrix, name = (
        (WATER, MATRIX, "check_water")
        if water
        else (RECIPE, json.dumps(brownian()), "_check_transport")
    )
    check = getattr(simulation, name)
    calls = []

    def checked(*args):
        result = check(*args)
        calls.append(1)
        _collection.mark("validationOnly")
        return result

    monkeypatch.setattr(simulation, name, checked)
    with citations.collect() as outer:
        resolve_simulation(recipe, aerosol=binding)
        cases = expand_sweep(matrix, aerosol=binding).cases
    assert len(calls) == 1 + len(cases)
    assert outer.cite().data()["runs"] == {}


def test_development_recipe_provenance(binding, tmp_path, monkeypatch):
    """The archive and its bound report retain the recording build."""
    version = "0.6.0.dev20261221"
    path = tmp_path / "history"
    companion = tmp_path / "citations.json"
    with monkeypatch.context() as build:
        build.setattr(analysis_io, "__version__", version)
        build.setattr(_citations, "__version__", version)
        run_simulation(
            RECIPE, aerosol=binding, output=path, citations_path=companion
        )
    assert load_analysis(path).metadata["package_version"] == version
    (snapshot,) = citations.load(companion, analysis=path).snapshots()
    assert snapshot.data()["version"] == version


def test_plain_and_bound_runs(binding, tmp_path, monkeypatch):
    """Capture changes only the optional execution identity in the archive."""
    path = tmp_path / "history"
    companion = tmp_path / "citations.json"

    def unexpected(*args, **kwargs):
        pytest.fail("ordinary recipe entered citation capture")

    rng = np.random.get_state()
    with monkeypatch.context() as m:
        m.setattr(_citations, "RecipeEvidence", unexpected)
        m.setattr(_citations, "load_catalog", unexpected)
        plain = run_simulation(RECIPE, aerosol=binding, output=path)
    assert set(tmp_path.iterdir()) == {binding, path}
    assert set(plain.metadata["source_identity"]) == {
        "simulation_sha256",
        "aerosol_sha256",
    }
    result = run_simulation(
        RECIPE, aerosol=binding, output=path, citations_path=companion
    )
    assert type(result) is type(plain) is AnalysisResult
    observed = citations.load(companion, analysis=path)
    (snap,) = observed.snapshots()
    data = snap.data()
    execution = result.metadata["source_identity"].pop("execution_id")
    assert UUID(execution).version == 4 and data["execution"] == execution
    assert result.metadata == plain.metadata
    assert (
        data["recipe"] == plain.metadata["source_identity"]["simulation_sha256"]
    )
    assert (
        data["artifact_digest"] == hashlib.sha256(path.read_bytes()).hexdigest()
    )
    assert data["boundary"] == "step 100, time 10.0 s"
    assert data["coverage"] == "partial"
    assert {
        "particula",
        "coagulation.brownian.kernel.optimized",
        "coagulation.discrete.gain.spline",
    } <= set(data["observed"])
    assert any("coagulation.brownian" in gap for gap in data["gaps"])
    assert observed.data()["works"]["Particula"]["priority"] == "P1"
    assert result.arrays.keys() == plain.arrays.keys()
    for key in result.arrays:
        np.testing.assert_array_equal(result.arrays[key], plain.arrays[key])
    np.testing.assert_equal(rng, np.random.get_state())
    assert observed.binding == "verified"
    with ZipFile(path, "a") as archive:
        archive.comment = b"same identities, different final bytes"
    with pytest.raises(ValueError, match="digest"):
        citations.load(companion, analysis=path)
    path.unlink()
    assert citations.load(companion).binding == "unverified"
    with pytest.raises(FileNotFoundError):
        citations.load(companion, analysis=path)


@pytest.mark.parametrize(
    "pair", ["input-analysis", "input-companion", "analysis-companion"]
)
@pytest.mark.parametrize("alias", ["identical", "symlink", "hardlink"])
def test_aliases_before_writes(binding, tmp_path, pair, alias):
    """Preserve every old file, including two names for the same inode."""
    paths = dict(
        input=binding,
        analysis=tmp_path / "history",
        companion=tmp_path / "cite",
    )
    paths["analysis"].write_bytes(b"old analysis")
    paths["companion"].write_bytes(b"old report")
    left, right = pair.split("-")
    target = paths[left]
    if alias == "identical":
        paths[right] = target
    else:
        link = tmp_path / "alias"
        if alias == "symlink":
            link.symlink_to(target)
        else:
            link.hardlink_to(target)
        paths[right] = link
    originals = {p: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(ValueError, match="differ"):
        run_simulation(
            RECIPE,
            aerosol=binding,
            output=paths["analysis"],
            citations_path=paths["companion"],
        )
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == originals


def test_identical_recipe_and_stale_ids(binding, tmp_path):
    """Updating a stale companion's digest cannot bind another execution."""
    output = tmp_path / "history"
    first, second = tmp_path / "one", tmp_path / "two"
    for path in (first, second):
        run_simulation(
            RECIPE, aerosol=binding, output=output, citations_path=path
        )
    a, b = (citations.load(p).snapshots()[0].data() for p in (first, second))
    assert a["recipe"] == b["recipe"] and a["execution"] != b["execution"]
    with pytest.raises(ValueError, match="identity"):
        citations.load(first, analysis=output)
    result = load_analysis(output)
    for key, value in [
        ("execution_id", a["execution"]),
        ("simulation_sha256", "f" * 64),
    ]:
        original = result.metadata["source_identity"][key]
        result.metadata["source_identity"][key] = value
        write_archive(
            output,
            kind="analysis",
            metadata=result.metadata,
            arrays=result.arrays,
        )
        digest = hashlib.sha256(output.read_bytes()).hexdigest()
        forged = _runs.Snapshot(_runs._json(dict(b, artifact_digest=digest)))
        path = tmp_path / key
        _runs.combine([forged]).save(path)
        with pytest.raises(ValueError, match="identity"):
            citations.load(path, analysis=output)
        result.metadata["source_identity"][key] = original


def test_interrupted_replacement(binding, tmp_path, monkeypatch):
    """A failure after the archive replacement leaves a detectable old pair."""
    output = tmp_path / "history"
    companion = tmp_path / "companion"
    run_simulation(
        RECIPE, aerosol=binding, output=output, citations_path=companion
    )
    stale = companion.read_bytes()
    replace = os.replace

    def interrupt(src, dest):
        if dest == companion:
            raise OSError("interrupted companion publication")
        replace(src, dest)

    monkeypatch.setattr(os, "replace", interrupt)
    with citations.collect() as outer:
        _collection.mark("earlier")
        with pytest.raises(OSError, match="interrupted"):
            run_simulation(
                RECIPE, aerosol=binding, output=output, citations_path=companion
            )
    assert outer.cite().snapshots()[0].data()["observed"] == ["earlier"]
    assert companion.read_bytes() == stale
    assert set(tmp_path.iterdir()) == {binding, output, companion}
    assert load_analysis(output).arrays["time"][-1] == 10
    with pytest.raises(ValueError, match="identity"):
        citations.load(companion, analysis=output)
    monkeypatch.undo()
    run_simulation(
        RECIPE, aerosol=binding, output=output, citations_path=companion
    )
    assert citations.load(companion, analysis=output).binding == "verified"


@pytest.mark.parametrize("companion", [False, True])
def test_accepted_dispatch_and_abort(companion, tmp_path, binding, monkeypatch):
    """A synthetic accepted process use survives only the complete recipe."""
    output = tmp_path / "history"
    sidecar = tmp_path / "cite" if companion else None
    process = _cpu_citations.Coagulation
    monkeypatch.setitem(
        _cpu_citations._PROCESS_RULES,
        (process, process.execute),
        lambda _: "synthetic",
    )
    with citations.collect() as run:
        run_simulation(
            RECIPE, aerosol=binding, output=output, citations_path=sidecar
        )
    report = run.cite()
    if companion:
        source = citations.load(sidecar, analysis=output)
        assert source.data()["runs"].items() <= report.data()["runs"].items()
        report = source
    assert {"particula", "synthetic"} <= set(
        report.snapshots()[0].data()["observed"]
    )
    originals = {p: p.read_bytes() for p in tmp_path.iterdir()}
    record = simulation.Recorder.record

    def reject_later(recorder, time, state):
        if time > 0:
            raise ValueError("rejected after advancing")
        record(recorder, time, state)

    monkeypatch.setattr(simulation.Recorder, "record", reject_later)
    with citations.collect() as rejected:
        with pytest.raises(ValueError, match="rejected after"):
            run_simulation(
                RECIPE, aerosol=binding, output=output, citations_path=sidecar
            )
    assert rejected.cite().data()["runs"] == {}
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == originals


def test_sweep_offline_selection(tmp_path):
    """Reopen only the chosen water cases by filename in another interpreter."""
    binding = tmp_path / "initial.aerosol"
    save_aerosol(water_box(), binding)
    plan = expand_sweep(MATRIX, aerosol=binding)
    selected = []
    for row, case in enumerate(plan.cases):
        result = run_simulation(
            case.recipe_json,
            aerosol=binding,
            expected_sha256=case.simulation_sha256,
            output=tmp_path / f"{row}.analysis",
            citations_path=tmp_path / f"{row}.json",
        )
        selected.append(result.metadata["source_identity"]["execution_id"])
    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-c",
            """
import json
from particula import citations
r = citations.load("1.json", analysis="1.analysis")
assert r.binding == "verified"
print(json.dumps(citations.combine(r, r).data()))
""",
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[3]),
        },
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(result.stdout)
    assert set(data["runs"]) == {selected[1]} and selected[0] != selected[1]
    snap = data["snapshots"][data["runs"][selected[1]]]
    assert set(snap["observed"]) == {
        "particula",
        "activity.ideal.mass",
        "condensation.euler",
        "condensation.flux",
        "condensation.inventory",
        "condensation.kelvin",
        "condensation.transition",
        "condensation.transport",
        "condensation.vapor_path",
        "gas.vapor_pressure.buck.liquid",
        "particle.transport.knudsen",
        "particle.transport.mean_thermal_speed",
    }
    assert snap["coverage"] == "partial" and any(
        "condensation.isothermal" in gap for gap in snap["gaps"]
    )


def test_one_result_with_linked_sources(binding, tmp_path):
    """Verify only the result of a lineage, never an input or unrelated run."""
    parent, child = tmp_path / "upstream", tmp_path / "downstream"
    for path in (parent, child):
        run_simulation(
            RECIPE,
            aerosol=binding,
            output=path,
            citations_path=path.with_suffix(".json"),
        )
    upstream, downstream = (
        citations.load(p.with_suffix(".json")) for p in (parent, child)
    )
    independent = tmp_path / "independent.json"
    citations.combine(upstream, downstream).save(independent)
    with pytest.raises(ValueError, match="one selected result"):
        citations.load(independent, analysis=parent)
    child_data = downstream.snapshots()[0].data()
    child_data["inherited_from"] = upstream.data()["runs"]
    linked = _runs.combine(
        [_runs.Snapshot(_runs._json(child_data)), *upstream.snapshots()]
    )
    saved = tmp_path / "linked.json"
    linked.save(saved)
    assert citations.load(saved, analysis=child).binding == "verified"
    with pytest.raises(ValueError, match="identity"):
        citations.load(saved, analysis=parent)


@pytest.mark.parametrize("fault", ["missing", "foreign"])
def test_check_reopened_artifact(binding, tmp_path, monkeypatch, fault):
    """Saving successfully must still be followed by reopening this result."""
    output = tmp_path / "analysis"
    companion = tmp_path / "companion"
    run_simulation(
        RECIPE, aerosol=binding, output=output, citations_path=companion
    )
    saved = simulation.save_analysis

    def wrong_output(*args, **kwargs):
        if fault == "missing":
            output.unlink()
        else:
            kwargs["source_identity"] = dict(
                kwargs["source_identity"], execution_id=str(UUID(int=42))
            )
            saved(*args, **kwargs)

    monkeypatch.setattr(simulation, "save_analysis", wrong_output)
    stale = companion.read_bytes()
    with citations.collect() as outer:
        with pytest.raises(
            FileNotFoundError if fault == "missing" else ValueError
        ):
            run_simulation(
                RECIPE, aerosol=binding, output=output, citations_path=companion
            )
    assert outer.cite().data()["runs"] == {} and companion.read_bytes() == stale
    with pytest.raises((FileNotFoundError, ValueError)):
        citations.load(companion, analysis=output)


@pytest.mark.parametrize("previous_format", [False, True])
@pytest.mark.parametrize("remove_forcing", [False, True])
def test_bound_load_recomputes_recipe_identity(
    binding, tmp_path, previous_format, remove_forcing
):
    """Consistent archive bytes cannot confirm an inconsistent recipe ID."""
    output, companion = tmp_path / "history", tmp_path / "original"
    result = run_simulation(
        RECIPE, aerosol=binding, output=output, citations_path=companion
    )
    snapshot = citations.load(companion).snapshots()[0].data()
    if remove_forcing:
        del result.metadata["configuration"]["forcing"]
    else:
        result.metadata["configuration"]["integration"]["steps"] += 1
    write_archive(
        output, kind="analysis", metadata=result.metadata, arrays=result.arrays
    )
    snapshot["artifact_digest"] = hashlib.sha256(
        output.read_bytes()
    ).hexdigest()
    if previous_format:
        del snapshot["artifact_kind"]
    stale = tmp_path / "stale"
    _runs.combine([_runs.Snapshot(_runs._json(snapshot))]).save(stale)
    with pytest.raises(ValueError, match="identity"):
        citations.load(stale, analysis=output)
    assert citations.load(stale).binding == "unverified"


@pytest.mark.parametrize("during_replace", [False, True])
def test_in_place_edit_during_publication(
    binding, tmp_path, monkeypatch, during_replace
):
    """Editing the open archive in place must preserve the prior companion."""
    output, companion = tmp_path / "history", tmp_path / "companion"
    run_simulation(
        RECIPE, aerosol=binding, output=output, citations_path=companion
    )
    original = companion.read_bytes()
    load_catalog = _citations.load_catalog

    def edit_archive():
        with ZipFile(output, "a") as archive:
            archive.comment = b"added after the initial archive hash"

    if during_replace:
        replace = os.replace

        def raced_replace(src, dst):
            replace(src, dst)
            if dst == companion:
                edit_archive()

        monkeypatch.setattr(os, "replace", raced_replace)
    else:

        def raced_catalog():
            edit_archive()
            return load_catalog()

        monkeypatch.setattr(_citations, "load_catalog", raced_catalog)
    with citations.collect() as outer:
        with pytest.raises(ValueError, match="changed"):
            run_simulation(
                RECIPE, aerosol=binding, output=output, citations_path=companion
            )
    assert outer.cite().data()["runs"] == {}
    assert companion.read_bytes() == original
    assert set(tmp_path.iterdir()) == {binding, output, companion}
    assert load_analysis(output).arrays["time"][-1] == 10
    with pytest.raises(ValueError, match="identity"):
        citations.load(companion, analysis=output)


@pytest.mark.parametrize(
    (
        "native_shape",
        "solver",
        "backend",
        "text_label",
        "input_id",
        "is_native",
    ),
    [
        (False, "cpu_native", "external", False, {}, False),
        (True, "cpu_native", "external", False, {}, False),
        (True, "external", "native CPU", False, {}, False),
        (True, "cpu_native", "native CPU", True, {}, False),
        (True, "cpu_native", "native CPU", False, {}, True),
        (
            True,
            "cpu_native",
            "native CPU",
            False,
            {"aerosol_sha256": None},
            False,
        ),
        (
            True,
            "cpu_native",
            "native CPU",
            False,
            {"aerosol_sha256": "placeholder"},
            False,
        ),
    ],
)
def test_external_legacy_simulation_label(
    binding,
    tmp_path,
    native_shape,
    solver,
    backend,
    text_label,
    input_id,
    is_native,
):
    """An external generator can use a digest for its own recipe encoding."""
    output, companion = tmp_path / "history", tmp_path / "generic"
    result = run_simulation(RECIPE, aerosol=binding, output=output)
    execution = str(UUID(int=123))
    external = (
        "external-recipe-001"
        if text_label
        else hashlib.sha256(b"external recipe encoding").hexdigest()
    )
    if not native_shape:
        result.metadata["configuration"] = {
            "kind": "simulation",
            "schema_version": "1",
            "initial_state": "aerosol",
            "model": "external",
        }
    result.metadata["numerical_settings"]["backend"] = solver
    result.metadata["source_identity"].update(
        execution_id=execution, simulation_sha256=external, **input_id
    )
    write_archive(
        output, kind="analysis", metadata=result.metadata, arrays=result.arrays
    )
    snapshot = _runs.capture(
        _citations.load_catalog(),
        execution=execution,
        observed=["particula"],
        coverage="partial",
        gaps=["external"],
        boundary="finished",
        backend=backend,
        recipe=external,
        artifact_digest=hashlib.sha256(output.read_bytes()).hexdigest(),
    )
    _runs.combine([snapshot]).save(companion)
    if is_native:
        # All persisted declarations match a pre-marker native producer.
        with pytest.raises(ValueError, match="recipe identity"):
            citations.load(companion, analysis=output)
    else:
        assert citations.load(companion, analysis=output).binding == "verified"


@pytest.mark.parametrize("fail_after_replace", [False, True])
def test_overlapping_writers(
    binding, tmp_path, monkeypatch, fail_after_replace
):
    """A paused writer protects both names, including through rollback."""
    output, companion = tmp_path / "A", tmp_path / "A.json"
    other, other_companion = tmp_path / "B", tmp_path / "B.json"
    original = run_simulation(
        RECIPE, aerosol=binding, output=output, citations_path=companion
    )
    saved = companion.read_bytes()
    check = _citations._check_saved_bytes
    calls = []

    def interleave(path, digest):
        check(path, digest)
        if path != output:
            return
        calls.append(1)
        if len(calls) >= 2:
            if len(calls) == 2 and fail_after_replace:
                raise ValueError("forced rollback")
            return
        # A is suspended immediately after its pre-publication byte check.
        for archive, record in (
            (output, companion),
            (output, other_companion),
            (other, companion),
        ):
            with pytest.raises(BlockingIOError, match="busy"):
                run_simulation(
                    RECIPE,
                    aerosol=binding,
                    output=archive,
                    citations_path=record,
                )
        # Disjoint outputs in the same directory are independent.
        run_simulation(
            RECIPE,
            aerosol=binding,
            output=other,
            citations_path=other_companion,
        )
        assert (
            citations.load(other_companion, analysis=other).binding
            == "verified"
        )

    monkeypatch.setattr(_citations, "_check_saved_bytes", interleave)
    if fail_after_replace:
        with pytest.raises(ValueError, match="forced rollback"):
            run_simulation(
                RECIPE, aerosol=binding, output=output, citations_path=companion
            )
        assert companion.read_bytes() == saved
    else:
        run_simulation(
            RECIPE, aerosol=binding, output=output, citations_path=companion
        )
        assert citations.load(companion, analysis=output).binding == "verified"
    assert len(calls) == 2
    monkeypatch.undo()
    latest = run_simulation(
        RECIPE, aerosol=binding, output=output, citations_path=companion
    )
    assert (
        original.metadata["source_identity"]
        != latest.metadata["source_identity"]
    )
    assert citations.load(companion, analysis=output).binding == "verified"
    assert citations.load(other_companion, analysis=other).binding == "verified"
    assert set(tmp_path.iterdir()) == {
        binding,
        output,
        companion,
        other,
        other_companion,
    }


def test_cross_process_reservations_and_recovery(tmp_path):
    """Another interpreter honors the claim and releases it on process death."""
    outputs = [tmp_path / name for name in ("A", "A.json", "B", "B.json")]
    code = """
import os, sys
from particula.recipes._citations import reserve_outputs
a, ca, b, cb = sys.argv[1:]
try:
    with reserve_outputs(a, ca):
        raise AssertionError("acquired the parent publisher's names")
except BlockingIOError:
    pass
with reserve_outputs(b, cb):
    os._exit(42)
"""
    with _citations.reserve_outputs(*outputs[:2]):
        child = subprocess.run(  # noqa: S603
            [sys.executable, "-c", code, *outputs],
            env={
                **os.environ,
                "PYTHONPATH": str(Path(__file__).resolve().parents[3]),
            },
            cwd=tmp_path,
            check=False,
        )
        assert child.returncode == 42
        with _citations.reserve_outputs(*outputs[2:]):
            pass
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("ordinary_file", [False, True])
def test_preserve_existing_lock_named_paths(binding, tmp_path, ordinary_file):
    """A caller can use the old lock directory name for files of their own."""
    output, companion = tmp_path / "history", tmp_path / "companion"
    root = tmp_path / ".particula-citation-locks"
    if ordinary_file:
        root.write_bytes(b"caller's file")
        owned = root
    else:
        owned = root / output.name
        owned.mkdir(parents=True)
    original = owned.stat()
    run_simulation(
        RECIPE, aerosol=binding, output=output, citations_path=companion
    )
    assert os.path.samestat(original, owned.stat())
    if ordinary_file:
        assert owned.read_bytes() == b"caller's file"
    else:
        assert list(owned.iterdir()) == []
    assert citations.load(companion, analysis=output).binding == "verified"


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires POSIX fork")
@pytest.mark.parametrize("abrupt", [False, True], ids=["returned", "exited"])
@pytest.mark.parametrize("file_guard", [False, True], ids=["native", "file"])
def test_forked_child_releases_claims(tmp_path, abrupt, file_guard):
    """A living descendant neither releases nor prolongs its parent's claims."""
    code = """
import os, sys
from pathlib import Path
from types import SimpleNamespace
from particula.recipes import _citations
root = Path.cwd()
if sys.argv[2] == "True":
    _citations.sys = SimpleNamespace(platform="darwin")
    Path.home = classmethod(lambda cls: root)
a, b = root / "analysis", root / "companion"
with _citations.reserve_outputs(a, b):
    reader, writer = os.pipe()
    if os.fork() == 0:
        os.close(reader)
        os.write(writer, b"Y")
        os.close(writer)
        # The test sends this byte only after waiting for the publisher's exit.
        if sys.stdin.buffer.read(1) == b"Y":
            with _citations.reserve_outputs(a, b):
                print("reacquired both", flush=True)
        os._exit(0)
    os.close(writer)
    assert os.read(reader, 1) == b"Y"
    os.close(reader)
    for name in (a, b):
        try:
            with _citations.reserve_outputs(name, root / "independent"):
                raise AssertionError("child released a live publisher's claim")
        except BlockingIOError:
            pass
    if sys.argv[1] == "True":
        os._exit(42)
"""
    with subprocess.Popen(  # noqa: S603
        [sys.executable, "-c", code, str(abrupt), str(file_guard)],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[3]),
            "OPENBLAS_NUM_THREADS": "1",
        },
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as publisher:
        assert publisher.wait(timeout=30) == (42 if abrupt else 0)
        output, _ = publisher.communicate(b"Y", timeout=30)
    assert output.strip() == b"reacquired both"


@pytest.mark.parametrize("water", [False, True])
def test_real_knudsen_preflight_is_suppressed(binding, monkeypatch, water):
    """Brownian preflight calls the real helper. Water divides inline."""
    from particula import particles

    recipe, matrix = RECIPE, json.dumps(brownian())
    if water:
        save_aerosol(water_box(), binding)
        recipe, matrix = WATER, MATRIX
    original = particles.get_knudsen_number
    calls = []

    def counted(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(result.shape)
        return result

    monkeypatch.setattr(particles, "get_knudsen_number", counted)
    with citations.collect() as direct:
        resolve_simulation(recipe, aerosol=binding)
    assert calls == ([] if water else [(4,)])
    assert direct.cite().snapshots() == ()
    calls.clear()
    with citations.collect() as planned:
        cases = expand_sweep(matrix, aerosol=binding).cases
    assert len(cases) > 0
    assert calls == ([] if water else [(4,)] * len(cases))
    assert planned.cite().snapshots() == ()
