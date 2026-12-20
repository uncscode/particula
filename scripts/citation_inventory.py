"""Inventory one Python source file or check enrolled citation coverage."""

import argparse
import ast
import json
import re
import tokenize
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "scripts/citation_coverage/records"
REFERENCE = re.compile(
    r"\b(?:references?|doi|bibliography)\b|10\.\d{4,9}/", re.I
)


class _Inventory(ast.NodeVisitor):
    """Collect lexical candidates without importing or resolving the module."""

    def __init__(self):
        self.owner = "<module>"
        self.symbols = {}
        self.imports = set()
        self.occurrences = defaultdict(int)

    def _definition(self, node):
        previous = self.owner
        if isinstance(node, ast.Module):
            name = previous
            kind = "module"
        else:
            name = (
                node.name
                if previous == "<module>"
                else f"{previous}.{node.name}"
            )
            kind = type(node).__name__
        self.occurrences[name] += 1
        if self.occurrences[name] > 1:
            name = f"{name}[{self.occurrences[name]}]"
        doc = ast.get_docstring(node) or ""
        self.symbols[name] = {
            "kind": kind,
            "line": getattr(node, "lineno", 1),
            "reference_hint": bool(REFERENCE.search(doc)),
            "calls": set(),
        }
        self.owner = name
        self.generic_visit(node)
        self.owner = previous

    def visit(self, node):
        """Group declarations, including nested and repeated definitions."""
        if isinstance(
            node,
            (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef),
        ):
            self._definition(node)
        else:
            super().visit(node)

    def visit_Call(self, node):  # noqa: N802
        """Record the source spelling, including unresolved dispatch."""
        self.symbols[self.owner]["calls"].add(ast.unparse(node.func))
        self.generic_visit(node)

    def visit_Import(self, node):  # noqa: N802
        """Show import statements as leads for investigating call targets."""
        self.imports.add(ast.unparse(node))

    visit_ImportFrom = visit_Import  # noqa: N815


def discover(path: Path) -> dict:
    """Read definitions, docstring hints, imports and call expressions."""
    with tokenize.open(path) as stream:
        tree = ast.parse(stream.read(), filename=str(path))
    visitor = _Inventory()
    visitor.visit(tree)
    for entry in visitor.symbols.values():
        entry["calls"] = sorted(entry["calls"])
    return {"symbols": visitor.symbols, "imports": sorted(visitor.imports)}


def _compare(label, discovered, reviewed):
    missing = sorted(set(discovered) - set(reviewed))
    stale = sorted(set(reviewed) - set(discovered))
    if missing or stale:
        raise ValueError(f"{label}: unclassified {missing}, stale {stale}")


def _inside(root, relative):
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root):
        raise ValueError(f"Expected a path within {root}: {relative}")
    return path


def _review_symbols(record, candidates, topic_scopes):
    reached = set()
    _compare("imports", candidates["imports"], record["imports"])
    _compare("symbols", candidates["symbols"], record["symbols"])
    for name, review in record["symbols"].items():
        calls = candidates["symbols"][name]["calls"]
        _compare(f"{name} calls", calls, review["calls"])
        for decision in review["decisions"]:
            if "scope" not in decision:
                continue
            scope = decision["scope"]
            entry = topic_scopes.get(scope, {})
            if entry.get("kind") not in {"method", "implementation"}:
                raise ValueError(f"{name}: unknown method scope {scope}")
            if ("pending" in entry) != (decision["status"] == "pending"):
                raise ValueError(f"{name}: pending status differs for {scope}")
            reached.add(scope)
    return reached


def _reachable(scopes, leaves):
    reachable = set()
    queue = list(leaves)
    while queue:
        scope = queue.pop()
        if scope not in reachable:
            reachable.add(scope)
            queue.extend(scopes[scope]["parents"])
    return reachable


def check_records(paths, root: Path = ROOT) -> list[dict]:
    """Compare enrolled modules with their reviewed topic records."""
    from jsonschema import Draft202012Validator
    from jsonschema.exceptions import ValidationError
    from particula.citations._catalog import load_catalog, read_json

    validator = Draft202012Validator(
        read_json(RECORDS.parent / "record-v1.schema.json")
    )
    catalogs = {}
    topics = {}
    reached = defaultdict(set)
    modules = set()
    results = []
    for path in paths:
        try:
            record = read_json(path)
            validator.validate(record)
            module = _inside(root, record["module"])
            if module in modules:
                raise ValueError(f"Duplicate enrollment: {module}")
            modules.add(module)
            catalog = _inside(root, record["catalog"])
            topic = _inside(catalog, record["topic"])
            if topic.name != "methods.json":
                raise ValueError("topic must name a methods.json")
            if catalog not in catalogs:
                catalogs[catalog] = load_catalog(catalog)
            key = catalog, topic
            if key not in topics:
                topics[key] = {s["id"]: s for s in read_json(topic)["scopes"]}
            candidates = discover(module)
            reached[catalog].update(
                _review_symbols(record, candidates, topics[key])
            )
        except (ValueError, OSError, SyntaxError, ValidationError) as error:
            raise ValueError(f"{path}: {error}") from error
        unindexed = [
            {"symbol": symbol, "call": call, "reason": review["reason"]}
            for symbol, entry in record["symbols"].items()
            for call, review in entry["calls"].items()
            if review["status"] == "unindexed"
        ]
        results.append(
            {
                "review": record,
                "candidates": candidates,
                "unindexed_dependencies": unindexed,
            }
        )

    for (catalog, topic), scopes in topics.items():
        reachable = _reachable(catalogs[catalog].scopes, reached[catalog])
        dead = scopes.keys() - reachable
        if dead:
            raise ValueError(f"{topic}: dead scopes {sorted(dead)}")
    return results


def main(argv=None):
    """Print the module inventory or checked reviews as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("module", nargs="?", type=Path, help="Python source file")
    mode.add_argument(
        "--check", action="store_true", help="check enrolled modules"
    )
    args = parser.parse_args(argv)
    try:
        if args.check:
            paths = sorted(RECORDS.glob("*.json"))
            if not paths:
                raise ValueError("No coverage records found")
            result = check_records(paths)
        else:
            result = discover(args.module)
    except (OSError, SyntaxError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
