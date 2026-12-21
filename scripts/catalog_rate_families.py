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
from particula.dynamics.chemistry.catalog.ro2 import C66O2_LOCK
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

# CAM 405a3f2. These are inspection notes for the pinned deck and driver.
# The labels alone do not identify a law across mechanisms.
_TSMLT1 = (
    "waccm:TSMLT1@"
    "7da64ddd0dc06f4a6be51c3bd5b26eca3f56d5bf9aab21f3022b1fe6228cef3d"
    ":catalog@c1b2d4dc00cb0cce22bda86b5be72a890f7afaffabcf08141c16ad2c5f519557"
)
# Direct edits of nonblank coefficients traced in this snapshot. The
# tracer reset changes the inventory independently of its loss coefficient.
_CAM_ADJUSTMENTS = {
    "usr_NH4_strat_tau": (
        "Reaction 528 (m_rxt_id.F90:530, mo_setrxt.F90:141,287,355) "
        "starts at 6.34e-08 1/s. Supply the 1-based model level k and "
        "the chemistry boundary troplevchem(i) for the same column i "
        "and time (dimensionless indices). mo_gas_phase_chemdr.F90:"
        "352,770-772 passes it as tropchemlev(i). mo_usrrxt.F90:"
        "265,455,1397-1407 retains the base at the boundary and sets "
        "the rate to zero for k = tropchemlev(i)+1:pver."
    ),
    "ST80_25_tau": (
        "Reaction 583 (m_rxt_id.F90:585, mo_setrxt.F90:159,287,373) "
        "needs the 1-based model level k and tropopause troplev(i) for "
        "the same column i and time (dimensionless indices). "
        "mo_gas_phase_chemdr.F90:82,351-352,899-905 sets loss to "
        "zero for k = 1:troplev(i) including the boundary and retains "
        "4.63e-07 1/s for k > troplev(i). Separately supply midpoint "
        "pressure for the tracer VMR reset to 200 ppbv only when "
        "pmid < 8000 Pa (mo_gas_phase_chemdr.F90:81,328,555-561)."
    ),
}
_AIR = "total M (molecule/cm^3)"
_WATER = (
    f"gas h2ovmr (mol/mol) times {_AIR} for water density (molecule/cm^3). "
    "H2O is solution species 231 here. Only the absent-species branch "
    "reads invariant H2O density directly (mo_usrrxt.F90:359,457-466)"
)
_CAM_LAWS = {
    "usr_CO_OH_b": (
        ("third_body", "falloff"),
        "730-743",
        f"supply {_AIR} for branch b. Check k0/(kinf/M), base-10 "
        "broadening with 0.6 and the separate CO_OH_M branch at deck "
        "line 901. Exclude the combined branch a",
    ),
    "usr_HNO3_OH": (
        ("third_body", "falloff"),
        "690-697",
        f"supply {_AIR} for the saturating term without broadening "
        "and retain the additive exp(460/T) term",
    ),
    "usr_HO2_HO2": (
        ("third_body", "water_density"),
        "749-762",
        "check the sum of thermal and M-dependent terms multiplied by "
        f"water enhancement. Supply {_WATER}. The separate heating path "
        "usrrxt_hrates (1414-1470) always uses h2ovmr*M and neutral T "
        "through kbot",
    ),
    "usr_SO3_H2O": (
        ("water_density",),
        "641-655",
        f"supply {_WATER}. M only converts water here. Check the embedded "
        "water factor and the deck H2O reactant before deriving SO3 loss (1/s)",
    ),
    "usr_CH3COCH3_OH": (
        (),
        "834-839",
        "retain both the exp(-2000/T) term and the constant offset",
    ),
    "usr_MCO3_NO2": (
        ("third_body",),
        "769-771",
        f"supply {_AIR}. Check (300/T)/M against the later explicit M "
        "factor (mo_adjrxt.F90:44) before converting to a bimolecular rate",
    ),
}
# Forward ID suffix, reverse routine lines, generated forward JPL call line.
# MPAN reads the custom MCO3 rate above instead of a JPL tuple.
_CAM_REVERSE = {
    "usr_CL2O2_M": ("tag_CLO_CLO_M", "628-635", 564),
    "usr_N2O5_M": ("tag_NO2_NO3", "660-667", 552),
    "usr_HO2NO2_M": ("tag_NO2_HO2", "706-713", 548),
    "usr_PAN_M": ("tag_CH3CO3_NO2", "779-786", 596),
    "usr_MPAN_M": ("usr_MCO3_NO2", "779-804", None),
    "usr_PBZNIT_M": ("tag_ACBZO2_NO2", "779-823", 620),
}


def _cam_tags(label):
    if label in _CAM_LAWS:
        yield "compound"
        yield from _CAM_LAWS[label][0]
    if label in _CAM_REVERSE:
        yield "compound"
        yield "reverse"
        if _CAM_REVERSE[label][2] is not None:
            yield "falloff"


def _host_tags(row):
    label = row["label"]
    if row["export_issue"] == "requires a host-defined rate routine":
        yield "routine"
        if row["snapshot"] == _TSMLT1:
            yield from _cam_tags(label)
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
    if row["host_routine"] or (
        row["snapshot"] == _TSMLT1 and label in _CAM_ADJUSTMENTS
    ):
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
    links = {}
    label = row["label"]
    if pool := row["dependencies"].get("ro2_pool"):
        needs.append(
            f"check {pool['member_count']} snapshot.RO2 slots in molecule/cm^3 "
            "at each stage, retaining shared reactants and partner blockers"
        )
    if row["snapshot"] == _TSMLT1 and label in _CAM_ADJUSTMENTS:
        needs = [_CAM_ADJUSTMENTS[label]]
    if row["snapshot"] == _TSMLT1 and label in _CAM_LAWS:
        _, lines, action = _CAM_LAWS[label]
        units = (
            "cm^6/molecule^2/s"
            if label == "usr_MCO3_NO2"
            else "cm^3/molecule/s"
        )
        needs = [
            f"mo_usrrxt.F90:{lines} needs neutral T (K). Verify the "
            f"pre-adjustment coefficient ({units}) and {action}"
        ]
    if "reverse" in tags:
        forward, lines, jpl = _CAM_REVERSE[label]
        source = f"mo_setrxt.F90:{jpl}" if jpl else "mo_usrrxt.F90:769-771"
        links["forward_id"] = _TSMLT1 + "/" + forward
        needs = [
            f"mo_usrrxt.F90:{lines} needs T (K), {_AIR} and enabled "
            f"{forward} from {source} before adjrxt (cm^6/molecule^2/s). "
            "Verify the thermal conversion to cm^3/molecule/s and subsequent M "
            "factor for loss (1/s). An absent forward index gives host zero"
        ]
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
        **links,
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
        ro2 = catalog.requirements([snapshots["mcm-full"]["id"] + "/1000"])
        if ro2["selection_sha256"] != C66O2_LOCK:
            raise ValueError("unexpected complete MCM 1000 lock")
        (output / "matrix.json").write_text(
            json.dumps(
                dict(snapshots=matrix, isolated=isolated, ro2=ro2),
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
