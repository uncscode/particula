"""Command-line access to the same chemistry catalog used by Python studies."""

import argparse
import json
import sqlite3
import sys

from particula.dynamics.chemistry.catalog.closed_box import (
    BoxInputError,
    bind_closed_box,
)
from particula.dynamics.chemistry.catalog.readers import SOURCES
from particula.dynamics.chemistry.catalog.sources import recipes
from particula.dynamics.chemistry.catalog.store import ChemistryCatalog


def main(argv=None):
    """Run environment diagnostics or a chemistry catalog command."""
    parser = argparse.ArgumentParser(prog="particula")
    top = parser.add_subparsers(dest="group", required=True)
    doctor = top.add_parser("doctor", help="inspect installed capabilities")
    doctor.add_argument("--json", action="store_true", help="write JSON")
    chem = top.add_parser("chem")
    commands = chem.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser(
        "fetch", help="install the release catalog or import a named source"
    )
    fetch.add_argument("recipe", nargs="?", choices=sorted(recipes()))
    fetch.add_argument("--catalog-version", help="pin a catalog data release")
    ingest = commands.add_parser(
        "import", help="cache and index local model files"
    )
    ingest.add_argument("source", choices=SOURCES)
    ingest.add_argument("file")
    ingest.add_argument("--release", required=True)
    ingest.add_argument("--mechanism", required=True)
    ingest.add_argument("--aerosol")
    ingest.add_argument("--companion", action="append", default=[])
    search = commands.add_parser(
        "search", help="find channels by exact source species"
    )
    search.add_argument("--species")
    search.add_argument(
        "--snapshot", help="restrict results to this snapshot ID"
    )
    search.add_argument("--source", choices=SOURCES)
    search.add_argument("--role", choices=["reactant", "product"])
    edits = commands.add_parser(
        "corrections", help="find proposed MCM corrections and affected losses"
    )
    edits.add_argument("--snapshot")
    edits.add_argument(
        "--product",
        help="exact product name, including the original for species edits",
    )
    show = commands.add_parser("show", help="inspect one reaction or snapshot")
    show.add_argument("id")
    export = commands.add_parser(
        "export", help="export selected IDs or replay a selection lock"
    )
    requirements = commands.add_parser(
        "requirements", help="inspect box inputs and blockers before export"
    )
    for command in (export, requirements):
        command.add_argument("ids", nargs="*")
        command.add_argument("--lock")
        command.add_argument(
            "--correction", help="select one proposed correction ID"
        )
        command.add_argument("--close-oxygen", action="store_true")
        command.add_argument(
            "--reservoir",
            metavar="GAS",
            help="include the reviewed omitted gas shown by chem show",
        )
    export.add_argument("--output", required=True)
    export.add_argument(
        "--target", choices=["lock", "native"], default="native"
    )
    bind = commands.add_parser(
        "bind", help="preflight a closed gas box without integrating"
    )
    bind.add_argument("--lock", required=True)
    bind.add_argument(
        "--inputs", required=True, help="initial or saved box JSON"
    )
    bind.add_argument("--output", help="save to a new JSON file")
    for p in (fetch, ingest, search, edits, show, export, requirements, bind):
        p.add_argument(
            "--json", action="store_true", help="write machine-readable JSON"
        )
    args = parser.parse_args(argv)
    if args.group == "doctor":
        from particula._doctor import run

        return run(as_json=args.json)
    return _chem(args, parser)


def _import_source(catalog, args):
    if args.command == "fetch":
        result = catalog.fetch(
            args.recipe, catalog_version=args.catalog_version
        )
        return catalog.show(result) if args.recipe is not None else result
    snap = catalog.import_file(
        args.source,
        args.file,
        release=args.release,
        mechanism=args.mechanism,
        companions=args.companion,
        aerosol=args.aerosol,
    )
    return catalog.show(snap)


def _notice_corrections(catalog, result):
    """Inspect a single import or each MCM snapshot in a release."""
    snapshots = (
        result["snapshots"].values() if "snapshots" in result else [result]
    )
    for snapshot in snapshots:
        if snapshot["source"] == "mcm":
            _notice_snapshot(catalog, snapshot["id"])


def _notice_snapshot(catalog, snapshot):
    """Keep the original manifest on stdout for downstream tools."""
    matches = catalog.corrections(snapshot=snapshot)
    if matches:
        losses = sum(
            "formation_id" in row["correction_option"] for row in matches
        )
        print(
            f"MCM records matching proposed Particula corrections: "
            f"{len(matches) - losses}. Diagnostic losses: {losses}. "
            "York has not confirmed these proposals. None applied. "
            f"Inspect with particula chem corrections --snapshot {snapshot}",
            file=sys.stderr,
        )


def _export(catalog, args):
    """Report source limits that a native mechanism has no field for."""
    policy = dict(
        lock_path=args.lock,
        close_oxygen=args.close_oxygen,
        reservoir=args.reservoir,
        correction=args.correction,
    )
    catalog.export(args.ids, args.output, target=args.target, **policy)
    result = {"output": args.output, "target": args.target}
    lock = catalog._selection(args.ids, **policy)
    if limit := lock.get("reservoir", {}).get("applicability"):
        result["applicability"] = limit
    return result


def _chem(args, parser):
    try:
        if args.command == "bind":
            box = bind_closed_box(lock_path=args.lock, inputs=args.inputs)
            if args.output:
                box.save(args.output)
            return _print_result(box.to_dict(), args.json)
        catalog = ChemistryCatalog(read_only=args.command == "requirements")
        if args.command in ("fetch", "import"):
            result = _import_source(catalog, args)
            if not args.json:
                _notice_corrections(catalog, result)
        elif args.command == "search":
            result = catalog.search(
                species=args.species,
                source=args.source,
                role=args.role,
                snapshot=args.snapshot,
            )
        elif args.command == "corrections":
            result = catalog.corrections(
                snapshot=args.snapshot, product=args.product
            )
        elif args.command == "show":
            result = catalog.show(args.id)
        elif args.command == "requirements":
            result = catalog.requirements(
                args.ids,
                lock_path=args.lock,
                close_oxygen=args.close_oxygen,
                reservoir=args.reservoir,
                correction=args.correction,
            )
        else:
            result = _export(catalog, args)
    except (ValueError, OSError, sqlite3.Error) as exc:
        _exit_error(parser, args, exc)
        return
    _print_result(result, args.json)


def _exit_error(parser, args, exc):
    error = {"error": str(exc)}
    if isinstance(exc, BoxInputError):
        error.update(type=type(exc).__name__, field=exc.field)
    parser.exit(2, (json.dumps(error) if args.json else str(exc)) + "\n")


def _print_result(result, as_json):
    if isinstance(result, list) and not as_json:
        for row in result:
            if option := row.get("correction_option"):
                print(
                    row["id"],
                    option["id"],
                    option["status"],
                    option.get("effective_equation", option["equation"]),
                    option["issue"],
                    sep="\t",
                )
            else:
                print(row["id"], row["equation"], sep="\t")
    else:
        print(
            json.dumps(result, indent=None if as_json else 2, allow_nan=False)
        )


if __name__ == "__main__":
    raise SystemExit(main())
