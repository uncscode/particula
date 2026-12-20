"""Index source rate evidence offline without evaluating expressions.

Run python -m scripts.catalog_rate_families --output NEW_DIRECTORY.
The input and operator descriptions come from whole-snapshot requirements.
Tags overlap and include leads, even for rows denied on material grounds.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from particula.dynamics.chemistry.catalog import ChemistryCatalog
from particula.dynamics.chemistry.catalog.e3sm import HO2NO2_LOCK
from particula.dynamics.chemistry.catalog.evidence import E3SM_SNAPSHOT
from particula.dynamics.chemistry.catalog.requirements import report
from scripts import audit_chemistry_catalog as audit

# Each ID, source line and unmodified expression is a minimal lookup key.
_OWNERS = {
    "camx": "CAMx exptbl and CMC lsrate1/lsrxn1",
    "pmcamx": "PMCAMx-SR exptbl and CMC lsrate7/lsrxn7",
    "pmcamx-soap": "PMCAMx-SR soachem",
    "pmcamx-soap-alt": "PMCAMx-SR alternative soachem",
    "mcm": "York KPP constants_mcm and equation generator",
    "mcm-full": "York complete KPP constants_mcm and equation generator",
    "cmaq": "CMAQ CRACMM2 RXNS_FUNC_MODULE and heterogeneous chemistry",
    "wrf-chem": "WRF-Chem KPP mozart_mosaic_4bin rate functions",
    "e3sm": "EAM chemUCI mo_setrxt, mo_usrrxt and llnl_O1D_to_2OH_adj",
    "waccm": "CAM WACCM MOZART reaction driver and mo_usrrxt",
}
_NEEDS = {
    "routine": "resolve tag to routine, arguments, switches and output units",
    "ions": "supply ion, neutral and electron temperatures (K), check switches",
    "heterogeneous": (
        "supply particle state, uptake law, phase transfers and signed budget"
    ),
    "third_body": "verify density basis, efficiencies and effective order",
    "falloff": "trace both limits, broadening and placement of air density",
    "named": "trace constant definitions, branch factors and hidden inputs",
    "compound": "resolve operator or expression, units and referenced rates",
    "adjusted": "reproduce the host adjustment with enabled indices",
    "orders": "verify CMC factors separately from material gain and loss",
    "photolysis": "verify channel and supply its frequency in 1/s",
    "pool": "supply pool definition, concentrations and time support",
    "bins": "supply oxidant history, bin inventories and yield basis",
}


def _host_tags(row):
    label = row["label"]
    if row["export_issue"] == "requires a host-defined rate routine":
        yield "routine"
        if label in {"usr_DMS_OH", "usr_SO2_OH"}:
            yield "third_body"
            if label == "usr_SO2_OH":
                yield "falloff"
        if label.startswith(("elec", "ion_")):
            yield "ions"
        if label.startswith("het"):
            yield "heterogeneous"
    if "heterogeneous" in row["dependencies"]:
        yield "heterogeneous"
    if row["host_routine"]:
        yield "adjusted"
    if row["source"] == "wrf-chem" and re.search(
        r"\b(?:usr\w+|Keff|THERMAL_T2|(?:JPL_)?TROEE?)\(",
        row["raw_expression"],
        re.I,
    ):
        yield "routine"


def _tags(row):
    meta = row["metadata"]
    expr = row["raw_expression"].upper()
    text = " ".join([expr, *meta.get("rate_definitions", {}).values()])
    operator = row["dependencies"].get("operator", {})
    signals = row["signals"]
    photo = row["dependencies"]["photolysis"] == "source diagnostic"
    yield from _host_tags(row)
    if photo:
        yield "photolysis"
    if "RO2" in signals:
        yield "pool"
    if "bin_yield" in signals:
        yield "bins"
    if "host_orders" in signals:
        yield "orders"
    if "paired_fixed_M" in signals:
        yield "paired_fixed_M"
    if (
        "M" in row["fixed"]
        or "M" in row["provisional_fixed"]
        or "M" in (row["orders"] or {})
        or operator.get("density")
        or re.search(r"\b(?:C_)?M\b", text)
    ):
        yield "third_body"
    if (
        "falloff" in row["export_issue"]
        or meta.get("rate_type") == "4"
        or operator.get("name") == "falloff"
        or "TROE" in expr
        or re.search(r"\b(?:K[FB]PAN|KBPPN)\b", expr)
        or re.search(r"\*F(?:C|D|PPN|\d+)\b", text)
    ):
        yield "falloff"
    if (
        row["rate_definitions"]
        or meta.get("host_rate")
        or (row["source"] == "mcm" and re.search(r"\bK\w+", expr))
    ):
        yield "named"
    if (expr and row["raw_kinetics"] is None and not photo) or operator:
        yield "compound"


def _row(rid, row, inputs):
    tags = sorted(set(_tags(row)))
    needs = [_NEEDS[tag] for tag in tags if tag in _NEEDS]
    if rid == E3SM_SNAPSHOT + "/HO2NO2f":
        needs = [
            "select only this ID, default oxygen, inputs.falloff=e3sm_ho2no2"
        ]
    if row["label"] in {"usr_DMS_OH", "usr_SO2_OH"}:
        lines = "683-697" if row["source"] == "e3sm" else "844-858"
        needs.append(
            f"mo_usrrxt.F90:{lines} needs T (K), M (molecule/cm^3), "
            "check O2 fraction or embedded falloff before applying M"
        )
    if row["label"] == "usr_NO2_aer":
        needs.append(
            "mo_usrrxt.F90:884-935 needs wet surfaces and diameters per mode, "
            "diffusion, molecular speed, gamma and the water budget"
        )
    return {
        "id": rid,
        "snapshot": row["snapshot"],
        "tags": tags,
        "review": needs,
        "inputs": inputs,
        **{
            k: row[k]
            for k in (
                "revision",
                "line",
                "equation",
                "raw_expression",
                "raw_rate_model",
                "metadata",
                "fixed",
                "provisional_fixed",
                "rate_review",
                "orders",
                "dependencies",
                "host_routine",
                "blockers",
                "signals",
                "source_atom_delta",
                "unknown",
                "export_issue",
            )
        },
    }


def _snapshot(catalog, work, key, snapshot, stream):
    lock = audit._selection(catalog, snapshot, work)
    audit._check_records(snapshot, lock["reactions"])
    data = report(lock)
    by_id = defaultdict(list)
    specs = data["inputs"]
    for index, spec in enumerate(specs):
        for rid in spec.pop("channels"):
            by_id[rid].append(index)
    counts: Counter[str] = Counter()
    for rid, channel in sorted(data["channels"].items()):
        row = _row(rid, channel, by_id[rid])
        counts.update(row["tags"])
        stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    return dict(
        snapshot=snapshot,
        owner=_OWNERS[key],
        inputs=specs,
        counts=counts,
        selection_sha256=lock["sha256"],
    )


def inventory(output: Path) -> None:
    """Write one row per release ID and per-snapshot input dictionaries."""
    output.mkdir(parents=True)
    with TemporaryDirectory() as scratch:
        work = Path(scratch)
        catalog = ChemistryCatalog(work / "db")
        snapshots = audit._install(catalog, work / "assets")
        with (output / "rates.jsonl").open("w", encoding="utf-8") as stream:
            matrix = {
                key: _snapshot(catalog, work, key, snapshot, stream)
                for key, snapshot in sorted(snapshots.items())
            }
        isolated = catalog.requirements([E3SM_SNAPSHOT + "/HO2NO2f"])
        if isolated["selection_sha256"] != HO2NO2_LOCK:
            raise ValueError("unexpected isolated lock")
        (output / "matrix.json").write_text(
            json.dumps(
                dict(snapshots=matrix, isolated=isolated),
                sort_keys=True,
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    inventory(parser.parse_args().output)
