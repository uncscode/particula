"""Regression coverage for the matrix-wide CI timing report."""

from scripts.ci_test_timings import module_totals, slowest


def test_module_totals_include_all_cases_and_phases():
    """Many short cases can outweigh a file with one individually slow test."""
    cases = {
        f"a/test.py::Test::test_case[{i}]": {"setup": 0.25, "call": 0.75}
        for i in range(25)
    }
    cases["b/test.py::test_single"] = {"call": 20, "teardown": 1}
    cases["c/test.py::test_skipped"] = {"setup": 0.5}
    assert module_totals(cases) == [
        (25, 25, "a/test.py"),
        (21, 1, "b/test.py"),
        (0.5, 1, "c/test.py"),
    ]


def test_slowest_ranks_distinct_cases_by_worst_single_observation():
    """A case running on several Pythons occupies one spot in the top 20."""
    rows = [
        {"nodeid": f"test_{i:02}", "total": i, "python": "3.12"}
        for i in range(25)
    ]
    rows.extend(
        [
            {"nodeid": "test_09", "total": 30, "python": "3.14"},
            {"nodeid": "test_02", "total": 24, "python": "3.13"},
        ]
    )
    result = slowest(rows)
    assert len(result) == len({row["nodeid"] for row in result}) == 20
    assert result[:3] == [rows[-2], rows[-1], rows[24]]
    assert result[-1]["nodeid"] == "test_06"
