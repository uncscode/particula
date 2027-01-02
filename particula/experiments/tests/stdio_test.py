"""Round trip the optional tools over real local stdio."""

import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from particula.execution.analysis_io import load_analysis
from particula.experiments import Experiment, ExperimentPlan
from particula.recipes import load_aerosol
from particula.recipes.tests.brownian_test import (
    check_tutorial_history,
    direct_history,
)

ROOT = Path(__file__).resolve().parents[3]
DOCUMENT = Path(__file__).parents[1] / "examples" / "brownian.json"


def test_stdio(tmp_path, monkeypatch):
    """Use separate server sessions for planning, execution and recovery."""
    pytest.importorskip("mcp")
    monkeypatch.chdir(tmp_path)
    asyncio.run(_exercise())


async def _exercise():
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "particula.experiments.mcp"],
        env={"PYTHONPATH": str(ROOT), "OPENBLAS_NUM_THREADS": "1"},
    )
    # Guard construction in the planning process itself. The execution and
    # recovery sessions below run the ordinary unmodified module.
    planning = StdioServerParameters(
        command=sys.executable,
        env=server.env,
        args=[
            "-c",
            """
import asyncio
from unittest.mock import patch
from particula.dynamics import BrownianCoagulationStrategy
from particula.experiments.mcp import main

with patch.object(
    BrownianCoagulationStrategy, "__init__", side_effect=AssertionError
):
    asyncio.run(main())
""",
        ],
    )
    document = json.loads(DOCUMENT.read_bytes())
    experiment = Experiment.from_json(DOCUMENT.read_bytes())
    async with (
        stdio_client(planning) as streams,
        ClientSession(*streams) as session,
    ):
        await session.initialize()
        tools = await session.list_tools()
        descriptions = {tool.name: tool.description for tool in tools.tools}
        for name in ("list_processes", "describe_process"):
            assert "tutorial-v1 only" in descriptions[name]
        processes = await session.call_tool("list_processes", {})
        assert processes.structuredContent == {
            "processes": ["coagulation.brownian"]
        }
        description = await session.call_tool(
            "describe_process", {"operation": "coagulation.brownian"}
        )
        assert description.structuredContent["profile_parameters"] == {
            "distribution_type": "discrete"
        }
        ambiguous = json.loads(DOCUMENT.read_bytes())
        ambiguous["aerosol"]["parameters"] = {"number_density": "10000 /cm^3"}
        validation = await session.call_tool(
            "validate_experiment", {"document": ambiguous}
        )
        assert (
            validation.structuredContent["issues"]
            == Experiment.from_json(json.dumps(ambiguous)).validate()
        )
        for invalid in (
            ambiguous,
            {**document, "target": "ssh"},
            {**document, "script": "a.py"},
        ):
            error = await session.call_tool(
                "plan_experiment", {"document": invalid}
            )
            assert error.isError
        assert not Path(".artifacts").exists()
        python = experiment.plan()
        recipe = (python.directory / "files/simulation.json").read_bytes()

        async def check_plan(request):
            preview = await session.call_tool(
                "plan_experiment", {"document": request}
            )
            assert not preview.isError, preview
            summary = preview.structuredContent
            for key in (
                "assumptions",
                "scientific_sha256",
                "aerosol_sha256",
                "estimates",
            ):
                assert summary[key] == python.summary[key]
            ref = {k: summary[k] for k in ("handle", "plan_sha256")}
            files = ExperimentPlan(**ref).directory / "files"
            assert (files / "simulation.json").read_bytes() == recipe
            return ref

        review = await check_plan(document)
        plan = ExperimentPlan(**review)
        for parameters in (
            {"median_radius": "80 nm", "number_density": "10000 /cm^3"},
            {"median_diameter": "1.6e-7 m", "number_density": "1e10 /m^3"},
        ):
            alias = json.loads(experiment.to_json())
            alias["aerosol"]["parameters"] = {
                "geometric_std": 1.5,
                **parameters,
            }
            await check_plan(alias)
        for changes in (
            {"target": "ssh"},
            {"path": "../other"},
            {"handle": "../other"},
        ):
            error = await session.call_tool(
                "run_experiment", {**review, **changes}
            )
            assert error.isError
        stale = await session.call_tool(
            "run_experiment", {**review, "plan_sha256": "0" * 64}
        )
        assert stale.isError
        assert stale.structuredContent["code"] == "stale_plan"
        assert not (plan.directory / "runs").exists()

        # Simulate interruption after the claim, before Compute reserved a run.
        interrupted = experiment.plan()
        (interrupted.directory / "submitted").touch()
        error = await session.call_tool(
            "run_experiment",
            {
                "handle": interrupted.handle,
                "plan_sha256": interrupted.plan_sha256,
            },
        )
        assert error.isError
        assert error.structuredContent["code"] == "not_found"
        assert "outcome is unknown" in error.structuredContent["message"]
        assert "do not resubmit" in error.structuredContent["message"]
        assert not (interrupted.directory / "runs").exists()
    async with (
        stdio_client(server) as streams,
        ClientSession(*streams) as session,
    ):
        await session.initialize()
        # The Python reference and the server own separate submissions.
        assert python.directory != plan.directory
        run, reference = await asyncio.gather(
            session.call_tool("run_experiment", review),
            asyncio.to_thread(python.run),
        )
        assert not run.isError, run
        assert run.structuredContent == plan.inspect().summary()
        assert len(json.dumps(run.structuredContent)) < 2048
    async with (
        stdio_client(server) as streams,
        ClientSession(*streams) as session,
    ):
        await session.initialize()
        result = await session.call_tool("inspect_results", review)
        assert result.structuredContent == run.structuredContent
        export = await session.call_tool("export_experiment", review)
        assert not export.isError, export
        bundle = plan.directory / export.structuredContent["bundle"]
        assert export.structuredContent["artifacts"] == [
            "experiment.json",
            "history.analysis",
            "initial.aerosol",
            "replay.py",
            "review.json",
            "simulation.json",
        ]
        assert (bundle / "simulation.json").read_bytes() == recipe
        observed = load_analysis(bundle / "history.analysis")
        native = direct_history(load_aerosol(bundle / "initial.aerosol"))
        check_tutorial_history(observed, native)
        expected = reference.history
        assert (
            observed.metadata["source_identity"]
            == expected.metadata["source_identity"]
        )
        assert observed.arrays.keys() == expected.arrays.keys()
        for key, array in expected.arrays.items():
            np.testing.assert_array_equal(observed.arrays[key], array)

        # Compute reports a corrupt retained copy with the original IDs.
        plan.inspect()._path.write_bytes(b"changed")
        failed = await session.call_tool("inspect_results", review)
        assert failed.isError
        assert failed.structuredContent["code"] == "integrity"
        assert failed.structuredContent["operation"] == "fetch"
        for field in ("run_id", "attempt"):
            assert (
                failed.structuredContent[field] == run.structuredContent[field]
            )


def test_chamber_stdio(tmp_path, monkeypatch):
    """Round-trip raw JSON over stdio and compare independent Python runs."""
    pytest.importorskip("mcp")
    monkeypatch.chdir(tmp_path)
    asyncio.run(_chamber_stdio())


async def _chamber_stdio():
    from dataclasses import replace

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    import particula as par
    from particula.experiments.examples.chamber import chamber
    from particula.experiments.tests.paired_test import (
        DOCUMENT as PAIRED,
    )
    from particula.experiments.tests.paired_test import check_histories

    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "particula.experiments.mcp"],
        env={"PYTHONPATH": str(ROOT), "OPENBLAS_NUM_THREADS": "1"},
    )
    document = PAIRED.read_text(encoding="utf-8").replace("6 hours", "130 s")
    async with (
        stdio_client(server) as streams,
        ClientSession(*streams) as session,
    ):
        await session.initialize()
        await _check_wall_issues(session)
        invalid_wall = json.loads(document.replace("0.5 m", "50 cm"))
        python_invalid = replace(chamber(), duration="130 s")
        collisions = par.BrownianCoagulation()
        loss = par.SphericalWallLoss(
            chamber_radius="50 cm", wall_eddy_diffusivity="0.001 1/s"
        )
        python_invalid.add_case("coagulation_only", [collisions])
        python_invalid.add_case("with_wall_loss", [collisions, loss])

        async def check_issues(*fields):
            payload = {"document": json.dumps(invalid_wall)}
            validation = await session.call_tool("validate_experiment", payload)
            assert not validation.isError, validation
            issues = python_invalid.validate()
            assert validation.structuredContent == {"issues": issues}
            assert all(field in " ".join(issues) for field in fields)
            rejected = await session.call_tool("plan_experiment", payload)
            assert rejected.isError
            assert rejected.structuredContent["code"] == "invalid"

        await check_issues("chamber_radius")
        del invalid_wall["aerosol"]["parameters"]["median_diameter"]
        del invalid_wall["aerosol"]["parameters"]["geometric_std"]
        python_invalid.aerosol = replace(
            python_invalid.aerosol, median_diameter=None, geometric_std=None
        )
        await check_issues("median_diameter", "geometric_std")
        invalid_wall["aerosol"]["parameters"]["material"] = "other"
        invalid_wall["environment"]["relative_humidity"] = "50 %"
        invalid_wall["execution"]["backend"] = "cuda"
        invalid_wall["integration"].update(
            duration="bad", time_step="bad", record_every="bad"
        )
        python_invalid.aerosol = replace(
            python_invalid.aerosol, material="other"
        )
        python_invalid.environment = replace(
            python_invalid.environment, relative_humidity="50 %"
        )
        python_invalid.backend = "cuda"
        python_invalid.duration = "bad"
        python_invalid.time_step = "bad"
        python_invalid.record_every = "bad"
        await check_issues(
            "median_diameter",
            "geometric_std",
            "chamber_radius",
            "material",
            "relative_humidity",
            "backend",
            "duration",
            "time_step",
            "record_every",
        )
        typo = await session.call_tool(
            "validate_experiment",
            {"document": document.replace("dry_chamber_v1", "dry_chamber_vl")},
        )
        assert typo.isError and "profile" in typo.structuredContent["message"]
        for invalid in (
            document.replace('"0 %"', "0.5"),
            document.replace("0 %", "50 %"),
            document.replace('"backend":', '"backend": "cpu", "backend":'),
        ):
            error = await session.call_tool(
                "plan_experiment", {"document": invalid}
            )
            assert error.isError
            assert error.structuredContent["code"] == "invalid"
            if "relative_humidity" in invalid and "0 %" not in invalid:
                assert "relative_humidity" in error.structuredContent["message"]
        assert not Path(".artifacts").exists()
        experiment = chamber()
        experiment.duration = "130 s"
        python = experiment.plan()
        preview = await session.call_tool(
            "plan_experiment",
            {"document": document.replace('"wall_loss"', '"loss"')},
        )
        assert not preview.isError, preview
        review = preview.structuredContent
        for key in (
            "assumptions",
            "scientific_sha256",
            "estimates",
            "aerosol_sha256",
            "warnings",
        ):
            assert review[key] == python.summary[key]
        reference = {key: review[key] for key in ("handle", "plan_sha256")}
        plan = ExperimentPlan(**reference)
        for name, case in review["cases"].items():
            path = f"cases/{name}/files/simulation.json"
            assert (python.directory / path).read_bytes() == (
                plan.directory / path
            ).read_bytes()
            for key in (
                "processes",
                "estimates",
                "scientific_sha256",
                "warnings",
            ):
                assert case[key] == python.summary["cases"][name][key]
        response = await session.call_tool("run_experiment", reference)
        assert not response.isError, response
        assert len(json.dumps(response.structuredContent)) < 8192
    async with (
        stdio_client(server) as streams,
        ClientSession(*streams) as session,
    ):
        await session.initialize()
        recovered = await session.call_tool("inspect_results", reference)
        assert recovered.structuredContent == response.structuredContent
        export = await session.call_tool("export_experiment", reference)
        assert not export.isError, export
        bundle = plan.directory / export.structuredContent["bundle"]
        artifacts = ["experiment.json", "initial.aerosol", "replay.py"]
        for case in ("coagulation_only", "with_wall_loss"):
            for filename in (
                "history.analysis",
                "receipt.json",
                "scientific_sha256.txt",
                "simulation.json",
            ):
                artifacts.append(f"cases/{case}/{filename}")
        assert export.structuredContent["artifacts"] == sorted(artifacts)
        assert all((bundle / path).is_file() for path in artifacts)
        expected = python.run()
        assert (
            expected.summary()["comparison"]
            == response.structuredContent["comparison"]
        )
        for name, history in expected.histories.items():
            observed = load_analysis(
                bundle / "cases" / name / "history.analysis"
            )
            check_histories(history, observed)

        await _check_mass_stop(session, document)


async def _check_wall_issues(session):
    """Real stdio validation matches Python in both case orders."""
    from particula.experiments.tests.paired_test import invalid_walls

    for reverse in (False, True):
        experiment, document = invalid_walls(reverse)
        payload = {"document": document}
        result = await session.call_tool("validate_experiment", payload)
        assert not result.isError
        issues = experiment.validate()
        assert len(issues) == 2
        assert result.structuredContent == {"issues": issues}
        rejected = await session.call_tool("plan_experiment", payload)
        assert rejected.isError
        assert rejected.structuredContent["message"].split("; ") == issues
    assert not Path(".artifacts").exists()


async def _check_mass_stop(session, document):
    """MCP must preserve the failed control and never retry the pair."""
    dense = await session.call_tool(
        "plan_experiment",
        {"document": document.replace("10000 /cm^3", "2000000 /cm^3")},
    )
    assert dense.structuredContent["runnable"]
    reference = {
        key: dense.structuredContent[key] for key in ("handle", "plan_sha256")
    }
    stopped = await session.call_tool("run_experiment", reference)
    assert stopped.isError
    error = stopped.structuredContent
    assert (error["state"], error["code"]) == ("failed", "budget")
    details = error["details"]
    assert details["case"] == "coagulation_only"
    assert details["time_s"] == 120
    assert details["max_relative_mass_residual_exclusive"] == 1.3e-4
    assert details["relative_mass_residual"] < -1.3e-4
    inspected = await session.call_tool("inspect_results", reference)
    report = inspected.structuredContent
    assert "comparison" not in report
    assert report["cases"]["with_wall_loss"]["state"] == "unstarted"
    failed = report["cases"]["coagulation_only"]
    for key in ("code", "state", "details", "message", "run_id", "attempt"):
        assert failed[key] == error[key]
    retry = await session.call_tool("run_experiment", reference)
    assert retry.structuredContent == report
    refused = await session.call_tool("export_experiment", reference)
    assert refused.isError and refused.structuredContent["code"] == "incomplete"
