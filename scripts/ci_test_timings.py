"""Rank complete pytest cases within each invocation and across CI workers."""

import json
import sys
from collections import defaultdict
from pathlib import Path

LIMIT = 20


def slowest(rows):
    """Keep the slowest observation of each node, breaking ties by ID."""
    ranked = sorted(rows, key=lambda r: (-r["total"], r["nodeid"], r["python"]))
    distinct = {}
    for row in ranked:
        distinct.setdefault(row["nodeid"], row)
        if len(distinct) == LIMIT:
            break
    return list(distinct.values())


def pytest_addoption(parser):
    """Enable compact timing artifacts for a single pytest invocation."""
    parser.addoption(
        "--ci-timings", type=Path, help="Write slowest cases to JSON"
    )


def module_totals(cases):
    """Rank files by all case phases, including fast parameterized calls."""
    totals = defaultdict(float)
    counts = defaultdict(int)
    for nodeid, phases in cases.items():
        module = nodeid.partition("::")[0]
        totals[module] += sum(phases.values())
        counts[module] += 1
    return [
        (totals[path], counts[path], path)
        for path in sorted(totals, key=lambda path: (-totals[path], path))
    ]


def pytest_terminal_summary(terminalreporter):
    """Combine pytest's setup, call and teardown times for each full node ID."""
    from pytest import TestReport

    output = terminalreporter.config.getoption("--ci-timings")
    if output is None:
        return
    cases = defaultdict(dict)
    for reports in terminalreporter.stats.values():
        for report in reports:
            # Nested subtest reports are already timed in their parent's call.
            if type(report) is TestReport:
                cases[report.nodeid][report.when] = report.duration

    terminalreporter.write_sep("=", "Test modules by cumulative seconds")
    for elapsed, count, module in module_totals(cases)[:LIMIT]:
        terminalreporter.write_line(
            f"{elapsed:8.2f}s  {count:5} cases  {module}"
        )

    rows = slowest(
        {
            "nodeid": nodeid,
            "python": f"{sys.version_info.major}.{sys.version_info.minor}",
            "suite": output.stem,
            "setup": phases.get("setup", 0.0),
            "call": phases.get("call", 0.0),
            "teardown": phases.get("teardown", 0.0),
            "total": sum(phases.values()),
        }
        for nodeid, phases in cases.items()
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows), encoding="utf-8")


def report(directory):
    """Print the global top 20 using the slowest observation of each case."""
    files = sorted(directory.rglob("*.json"))
    if not files:
        raise SystemExit("No pytest timing reports found")
    rows = slowest(
        row
        for path in files
        for row in json.loads(path.read_text(encoding="utf-8"))
    )
    print(f"Slowest {len(rows)} distinct tests from {len(files)} pytest runs")
    print("Seconds, ranked by the slowest complete observation per test.")
    print("   Total    Setup     Call Teardown  Python  Suite  Test ID")
    for row in rows:
        print(
            f"{row['total']:8.2f} {row['setup']:8.2f} {row['call']:8.2f} "
            f"{row['teardown']:8.2f}  {row['python']}  {row['suite']}  "
            f"{row['nodeid']}"
        )


if __name__ == "__main__":
    report(Path(sys.argv[1]))
