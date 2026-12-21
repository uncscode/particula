"""Freeze and replay small CPU networks from the offline singleton audit.

Run without --shard to write the design, then replay shards 0 through 5
in order. See the gas chemistry validation study for limits and exclusions.
"""

import argparse
import hashlib
import json
from collections import Counter
from itertools import combinations, permutations, product
from pathlib import Path
from tempfile import TemporaryDirectory

from particula.dynamics.chemistry.catalog import ChemistryCatalog
from scripts import audit_chemistry_catalog as audit
from scripts import catalog_network_checks as checks
from scripts import catalog_pair_screen as pairs

SEED = 20261221
MODES = ("closed", "constant", "step")
PIN = "c64b1e79efec5ec9bdd8d8851cabad32e0b9dcfbd3f75755158604da217d78a4"


def _rank(value):
    return hashlib.sha256(f"{SEED}:{value}".encode()).digest()


def _terms(factors):
    return set(combinations(enumerate(factors), 2))


def covering_array(profiles):
    """Cover all feasible two-factor terms plus every structural profile."""
    options = {
        (*profile, mode): _terms((*profile, mode))
        for profile, mode in product(sorted(profiles), MODES)
    }
    terms = set().union(*options.values())
    remaining = terms.copy()
    selected = []
    while remaining:
        best = max(options, key=lambda x: len(options[x] & remaining))
        selected.append(best)
        remaining -= options.pop(best)
    covered = {case[:-1] for case in selected}
    selected.extend(
        (*p, "closed") for p in sorted(profiles) if p not in covered
    )
    if set().union(*map(_terms, selected)) != terms:
        raise ValueError("missed factor pair")
    return selected, len(terms)


def _trio(rows):
    ids = [
        next(
            rid
            for rid, r in rows.items()
            if r["configuration"] == "waccm" and r["label"] == name
        )
        for name in checks.TRIO
    ]
    for size in (1, 2, 3):
        for group in combinations(ids, size):
            yield dict(
                ids=group, mode="closed", oxygen=False, orders="all", shard=0
            )


def design(rows):
    """Seed ID order before choosing witnesses. Reserve 16 unseen pairings."""
    rows = {k: rows[k] for k in sorted(rows, key=_rank)}
    counts, flags, nodes, edges, strata, witness = pairs.screen(rows)
    if counts != dict(
        ineligible=190480480,
        conflict=319,
        cross_snapshot=347004,
        candidate=2321882,
    ) or set(nodes) != {rid for edge in edges for rid in edge}:
        raise ValueError("changed coverage")
    cases = list(_trio(rows))
    array, terms = covering_array(strata)
    for case in array:
        profile, mode = case[:-1], case[-1]
        cases.append(
            dict(
                ids=witness[profile],
                mode=mode,
                oxygen=profile[-1],
                orders="all",
                shard=0,
                profile=profile,
            )
        )
    used = {frozenset(c["ids"]) for c in cases}
    remaining = [p for p in edges if frozenset(p) not in used]
    remaining.sort(key=_rank)
    for i, edge in enumerate(remaining):
        cases.append(
            dict(
                ids=edge,
                mode="closed",
                oxygen=any(rows[r]["route"] == "oxygen_only" for r in edge),
                orders="listed",
                shard=5 if i < 16 else 1 + i % 4,
            )
        )
    cases.sort(key=lambda c: c["shard"])
    return dict(
        manifest=audit.MANIFEST_SHA256,
        dispositions=pairs.DISPOSITIONS,
        seed=SEED,
        routes=Counter(r["route"] for r in rows.values()),
        gaps=Counter(gap for r in rows.values() for gap in r["gaps"]),
        pairs=counts,
        flags=flags,
        nodes=nodes,
        profiles=sorted(strata.items()),
        factor_pairs=terms,
        array_rows=len(array),
        cases=cases,
    )


def _run(catalog, case, path):
    ids = case["ids"]
    orders = permutations(ids) if case["orders"] == "all" else [ids]
    results: list[dict] = []
    for order in orders:
        lock = checks.selection(catalog, order, case["oxygen"])
        for reverse in (False, True):
            result = checks.exercise(lock, path, case["mode"], reverse)
            if results:
                checks.compare(results[0], result)
            results.append(dict(result, order=order))
    return results


def _replay(catalog, work, output, shard):
    raw = (output / "plan.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("changed plan")
    audit._install(catalog, work / "assets")
    runs = 0
    component = budget = 0.0
    with (output / f"shard-{shard}.jsonl").open("x") as stream:
        for case in json.loads(raw)["cases"]:
            if case["shard"] != shard:
                continue
            try:
                results = _run(catalog, case, work / "case.lock")
            except Exception as exc:
                exc.add_note(f"stopped on {case}")
                raise
            runs += len(results)
            for result in results:
                for sample in result["samples"]:
                    component = max(component, sample["error"])
                    budget = max(budget, *sample["budgets"].values())
            stream.write(
                json.dumps(dict(case=case, results=results), allow_nan=False)
                + "\n"
            )

    if runs != (386, 566, 566, 566, 566, 32)[shard]:
        raise ValueError("missing runs")
    print(
        json.dumps(
            dict(
                shard=shard,
                runs=runs,
                max_component=component,
                max_budget=budget,
            )
        )
    )


def main():
    """Write a new design or a single non-overwriting evidence shard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--singletons", type=Path)
    group.add_argument("--shard", type=int, choices=range(6))
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        work = Path(temp)
        catalog = ChemistryCatalog(work / "catalog")
        if args.shard is not None:
            _replay(catalog, work, args.output, args.shard)
            return
        plan = design(pairs.inventory(catalog, work, args.singletons))
        raw = json.dumps(plan, sort_keys=True, indent=2).encode() + b"\n"
        if hashlib.sha256(raw).hexdigest() != PIN:
            raise ValueError("changed plan")
        args.output.mkdir(parents=True)
        (args.output / "plan.json").write_bytes(raw)
        print(json.dumps(plan["pairs"]))


if __name__ == "__main__":
    main()
