"""Optional stdio tools for local experiments."""

import asyncio
import json
from uuid import uuid4

from particula.experiments import (
    Experiment,
    ExperimentError,
    ExperimentPlan,
    describe_process,
    list_processes,
)

_DOCUMENT = {"document": {"type": ["object", "string"]}}
_REVIEW = {
    "handle": {"type": "string", "pattern": "^[a-f0-9]{32}$"},
    "plan_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
}
_TOOLS = {
    "list_processes": ("List operations for tutorial-v1 only.", {}),
    "describe_process": (
        "Describe an operation for tutorial-v1 only.",
        {"operation": {"type": "string"}},
    ),
    "validate_experiment": (
        "Check a local experiment without staging.",
        _DOCUMENT,
    ),
    "plan_experiment": (
        "Prepare and preview local cases without launching.",
        _DOCUMENT,
    ),
    "run_experiment": ("Run the explicitly reviewed local plan once.", _REVIEW),
    "inspect_results": (
        "Recover verified results without submitting.",
        _REVIEW,
    ),
    "export_experiment": (
        "Save verified replay inputs and history within the case.",
        _REVIEW,
    ),
}


def _call(name: str, arguments: dict) -> dict:
    if name == "list_processes":
        return {"processes": list_processes()}
    if name == "describe_process":
        return describe_process(arguments["operation"])
    if name in ("plan_experiment", "validate_experiment"):
        document = arguments["document"]
        experiment = Experiment.from_json(
            document
            if isinstance(document, str)
            else json.dumps(document, allow_nan=False)
        )
        if name == "validate_experiment":
            return {"issues": experiment.validate()}
        return experiment.plan().summary
    plan = ExperimentPlan(**arguments)
    if name == "run_experiment":
        return plan.run().summary()
    if name == "inspect_results":
        return plan.inspect().summary()
    if name == "export_experiment":
        bundle = plan.inspect().save(plan.directory / uuid4().hex)
        return {
            "handle": plan.handle,
            "bundle": bundle.name,
            "artifacts": sorted(
                path.relative_to(bundle).as_posix()
                for path in bundle.rglob("*")
                if path.is_file()
            ),
        }
    raise ValueError("unknown experiment tool")


async def main() -> None:
    """Serve only the closed recipe operations on standard input/output."""
    from mcp import types
    from mcp.server.lowlevel import Server
    from mcp.server.stdio import stdio_server

    server = Server("particula-experiments")

    @server.list_tools()
    async def tools():
        """Reject extra arguments, including paths and target overrides."""
        return [
            types.Tool(
                name=name,
                description=description,
                inputSchema={
                    "type": "object",
                    "properties": fields,
                    "required": list(fields),
                    "additionalProperties": False,
                },
            )
            for name, (description, fields) in _TOOLS.items()
        ]

    @server.call_tool()
    async def call(name: str, arguments: dict):
        """Keep failure codes and identifiers visible to the client."""
        try:
            return await asyncio.to_thread(_call, name, arguments)
        except ExperimentError as error:
            issue: dict = {
                "code": error.code,
                "message": str(error),
                **error.ids,
            }
            if error.state is not None:
                issue["state"] = error.state
            if error.operation is not None:
                issue["operation"] = error.operation
            if error.details is not None:
                issue["details"] = error.details
        except (ValueError, RecursionError) as error:
            issue = {"code": "invalid", "message": str(error)[:512]}
        except OSError:
            issue = {
                "code": "local_io",
                "message": "Check the local case workspace",
            }
        return types.CallToolResult(
            isError=True,
            structuredContent=issue,
            content=[types.TextContent(type="text", text=json.dumps(issue))],
        )

    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
