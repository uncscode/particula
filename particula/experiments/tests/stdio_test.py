"""Round trip the optional tools over real local stdio."""

import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from particula.execution.analysis_io import load_analysis
from particula.experiments import Experiment, ExperimentPlan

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
    document = json.loads(DOCUMENT.read_bytes())
    experiment = Experiment.from_json(DOCUMENT.read_bytes())
    async with (
        stdio_client(server) as streams,
        ClientSession(*streams) as session,
    ):
        await session.initialize()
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
        preview = await session.call_tool(
            "plan_experiment", {"document": document}
        )
        assert not preview.isError, preview
        summary = preview.structuredContent
        review = {k: summary[k] for k in ("handle", "plan_sha256")}
        plan = ExperimentPlan(**review)
        python = experiment.plan()
        for key in (
            "assumptions",
            "scientific_sha256",
            "aerosol_sha256",
            "estimates",
        ):
            assert summary[key] == python.summary[key]
        assert (plan.directory / "files/simulation.json").read_bytes() == (
            python.directory / "files/simulation.json"
        ).read_bytes()
        for changes in (
            {"target": "ssh"},
            {"path": "../other"},
            {"plan_sha256": "0" * 64},
            {"handle": "../other"},
        ):
            error = await session.call_tool(
                "run_experiment", {**review, **changes}
            )
            assert error.isError
        assert not (plan.directory / "runs").exists()
    async with (
        stdio_client(server) as streams,
        ClientSession(*streams) as session,
    ):
        await session.initialize()
        run = await session.call_tool("run_experiment", review)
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
        observed = load_analysis(bundle / "history.analysis")
        expected = python.run().history
        assert (
            observed.metadata["source_identity"]
            == expected.metadata["source_identity"]
        )
        assert observed.arrays.keys() == expected.arrays.keys()
        for key, array in expected.arrays.items():
            np.testing.assert_array_equal(observed.arrays[key], array)
