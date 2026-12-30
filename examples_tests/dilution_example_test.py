"""Runtime regressions for the CPU dilution example."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import numpy as np
import numpy.testing as npt
import pytest
from particula_docs import documentation_path

EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "docs/studies/examples/particle-processes/sources-and-dilution/cpu_dilution.py"
)


def _load_example():
    """Load the standalone example without package-importing docs."""
    spec = importlib.util.spec_from_file_location(
        "cpu_dilution_example", EXAMPLE_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cpu_dilution_example_executes_exact_public_api_decay() -> None:
    """Example decays every concentration domain exactly."""
    result = _load_example().run_example()
    factor = np.exp(-result.coefficient * result.time_step)

    assert np.isfinite(factor)
    assert 0.0 < factor < 1.0
    for initial, final in (
        (result.particle_initial, result.particle_final),
        (result.partitioning_initial, result.partitioning_final),
        (result.gas_only_initial, result.gas_only_final),
    ):
        assert initial.shape == final.shape
        assert np.all(initial > 0.0)
        assert np.all(final > 0.0)
        assert np.all(final < initial)
        npt.assert_allclose(final, initial * factor, rtol=1e-12, atol=0.0)


def test_cpu_dilution_example_uses_public_runnable_call_chain() -> None:
    """The executable example teaches the supported public runnable API."""
    tree = ast.parse(EXAMPLE_PATH.read_text(encoding="utf-8"))
    run_example = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "run_example"
    )
    calls = {
        ast.unparse(node.func)
        for node in ast.walk(run_example)
        if isinstance(node, ast.Call)
    }
    assert {
        "par.dynamics.DilutionStrategy",
        "par.dynamics.Dilution",
        "dilution.execute",
    } <= calls


def test_cpu_dilution_example_imports_only_public_dependencies() -> None:
    """The example does not reach into concrete implementation modules."""
    tree = ast.parse(EXAMPLE_PATH.read_text(encoding="utf-8"))
    imports = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    from_imports = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    }
    assert imports == {"numpy", "particula"}
    assert from_imports <= {"__future__"}


def test_cpu_dilution_example_results_are_isolated_snapshots() -> None:
    """Fresh calls and all initial/final snapshots own independent arrays."""
    example = _load_example()
    first = example.run_example()
    second = example.run_example()

    for initial, final, other in (
        (first.particle_initial, first.particle_final, second.particle_initial),
        (
            first.partitioning_initial,
            first.partitioning_final,
            second.partitioning_initial,
        ),
        (first.gas_only_initial, first.gas_only_final, second.gas_only_initial),
    ):
        assert not np.shares_memory(initial, final)
        assert not np.shares_memory(initial, other)
        snapshot = other.copy()
        initial[...] = -1.0
        npt.assert_array_equal(other, snapshot)


def test_cpu_dilution_example_result_rejects_metadata_reassignment() -> None:
    """Example result keeps its execution metadata immutable."""
    result = _load_example().run_example()
    with pytest.raises(AttributeError, match="ExampleResult is immutable"):
        result.coefficient = 1.0


def test_cpu_dilution_example_main_reports_all_domains(capsys) -> None:
    """Example command reports metadata and before/after snapshots."""
    _load_example().main()
    output = capsys.readouterr().out.lower()
    for label in (
        "coefficient",
        "duration",
        "decay factor",
        "particle before",
        "particle after",
        "partitioning before",
        "partitioning after",
        "gas-only before",
        "gas-only after",
    ):
        assert label in output


def test_material_vapor_guide():
    """The material exchanges only with the vapor during the room flush."""
    guide = documentation_path() / "guide/processes/dilution.md"
    section = guide.read_text(encoding="utf-8").split(
        "## Let a material release vapor"
    )[1]
    source = section.split("```python\n", 1)[1].split("```", 1)[0]
    state = {}
    exec(compile(source, str(guide), "exec"), state)  # noqa: S102
    room = state["room"]
    npt.assert_allclose(
        [
            room.gas.concentration[0, 1],
            state["stored"] / 100,
            state["exhaust"] / 100,
        ],
        np.array([1.656864, 10.626001, 0.717135]) * 1e-9,
        rtol=0,
        atol=6e-16,
    )
    npt.assert_allclose(
        [room.gas.concentration[0, 0], room.particles.population[0, 0]],
        np.array([2e-9, 100.0]) * np.exp(-0.5),
        rtol=1e-12,
        atol=0,
    )
    npt.assert_array_equal(room.particles.masses, [[[1e-18]]])
