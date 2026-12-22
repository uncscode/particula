"""Match proposed Particula product edits against pinned York MCM evidence."""

import hashlib
import json
from copy import deepcopy
from functools import cache
from importlib.resources import files

from particula.dynamics.chemistry.catalog.reservoir import GasTerm

FORMAT = "particula.mcm-correction-selection/1"
ASSET = "mcm_corrections.json"
SHA256 = "b2d017c58d25a4e659a3790e46f9fa5c7a02d238eb27653e9e30899c7a55be88"


def database_bytes():
    """Read the same checked sidecar in a source checkout and a wheel."""
    data = files(__package__).joinpath(ASSET).read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("MCM correction database checksum mismatch")
    return data


@cache
def _database():
    return json.loads(database_bytes())


def _match(record):
    """Allow relabeled advisory matches, never activate from a label."""
    if record["source"] != "mcm":
        return None
    for edit in _database()["corrections"]:
        if (
            record["reactants"] == edit["reactants"]
            and record["products"] == edit["products"]
            and "".join(record["expression"].split()) == edit["expression"]
        ):
            return edit
    return None


def _direct_issue(record, manifest, edit):
    """Check complete York bytes, parsed evidence and local snapshot ID."""
    from particula.dynamics.chemistry.catalog.store import _fingerprint, _json

    data = _database()
    expected = data["files"]
    supplied = manifest["files"]
    digests = [f["sha256"] for f in supplied]
    missing = [f["name"] for f in expected if f["sha256"] not in digests]
    if missing:
        return "Missing or changed York files: " + ", ".join(missing)
    if (
        len(supplied) != len(expected)
        or digests[0] != expected[0]["sha256"]
        or len(set(f["name"] for f in supplied)) != len(supplied)
        or (
            supplied != expected
            and any(set(f) != {"name", "sha256"} for f in supplied)
        )
    ):
        return "Expected only the complete York KPP and both companions"
    identity = dict(
        source="mcm",
        release="3.3.1",
        mechanism=manifest.get("mechanism"),
        files=supplied,
        aerosol=None,
        importer_version=5,
    )
    snapshot = f"mcm:{identity['mechanism']}@{_fingerprint(identity)}"
    source = {k: v for k, v in record.items() if k not in {"snapshot", "id"}}
    if (
        _json(manifest)
        != _json(dict(identity, count=16698, RO2=manifest.get("RO2")))
        or _fingerprint(manifest.get("RO2")) != data["pool_sha256"]
        or record["snapshot"] != snapshot
        or record["id"] != f"{snapshot}/{edit['label']}"
        or _fingerprint(source) != edit["source_record_sha256"]
    ):
        return "Expected the unmodified MCM 3.3.1 source record and provenance"
    return ""


def _issue(record, manifest, edit):
    from particula.dynamics.chemistry.catalog.store import _fingerprint

    if "source_snapshot" not in manifest:
        return _direct_issue(record, manifest, edit)
    if (
        _fingerprint(record) != edit["catalog_record_sha256"]
        or _fingerprint(manifest) != _database()["catalog_manifest_sha256"]
    ):
        return "Expected the unmodified catalog 1.0.0 record and provenance"
    return ""


def discovery(record, manifest):
    """Describe an alternative and report any missing application evidence."""
    edit = _match(record)
    if edit is None:
        return {}
    data = _database()
    option = dict(
        **deepcopy(edit),
        status=data["status"],
        version=data["version"],
        database_sha256=SHA256,
        archive=data["archive"],
        issue=_issue(record, manifest, edit),
    )
    return {"correction_option": option}


def _oxygen(edit):
    signed = edit["oxygen_stoichiometry"]
    if not signed:
        return None
    return GasTerm(
        "O2",
        (("O", 2),),
        signed,
        edit["oxygen_order"],
        tuple(edit["references"]),
        "Excess O2 throughout. No oxygen-limited kinetics."
        if signed < 0
        else None,
    )


def _selection(lock, identifier):
    """Compile a detached product change, then add any material-only O2."""
    from particula.dynamics.chemistry.catalog.native import (
        _assemble,
        _native_rate,
        _stoichiometry,
    )

    if (
        lock["close_oxygen"] is not False
        or len(lock["reactions"]) != 1
        or len(lock["snapshots"]) != 1
    ):
        raise ValueError(
            "correction requires an isolated channel without --close-oxygen"
        )
    (record,) = lock["reactions"]
    manifest = lock["snapshots"][record["snapshot"]]
    edit = discovery(record, manifest).get("correction_option")
    if not edit or identifier != edit["id"]:
        raise ValueError("no matching MCM correction for this selection")
    if issue := edit.pop("issue"):
        raise ValueError(issue)
    metadata = record["metadata"]
    effective = dict(
        record,
        products=edit["proposed_products"],
        metadata=dict(
            metadata, elements=metadata["elements"] | edit["added_elements"]
        ),
    )
    term = _oxygen(edit)
    reaction, species, order = _stoichiometry(effective, False, term)
    source = record.get("source_id", record["id"])
    reaction["id"] = f"{source}#{identifier}@{SHA256}"
    reaction["rate"] = _native_rate(record["kinetics"], order)
    mechanism = _assemble(species, [reaction])
    edit["native_reaction"] = mechanism.reactions[0].to_dict()
    selected = dict(
        format=FORMAT,
        snapshots=lock["snapshots"],
        reactions=lock["reactions"],
        close_oxygen=False,
        correction=edit,
    )
    if term:
        selected["reservoir"] = term.declaration()
    return selected, mechanism


def select(lock, identifier):
    """Pin one explicit hypothesis with its effective native channel."""
    return _selection(lock, identifier)[0]


def locked_correction(lock):
    """Rebuild every field on replay, even after checksum regeneration."""
    from particula.dynamics.chemistry.catalog.store import _json

    if lock["format"] != FORMAT:
        if "correction" in lock:
            raise ValueError("unexpected correction in ordinary selection")
        return None
    try:
        expected, mechanism = _selection(lock, lock["correction"]["id"])
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("invalid correction lock") from exc
    if _json(expected) != _json(
        {k: v for k, v in lock.items() if k != "sha256"}
    ):
        raise ValueError("correction differs from the pinned hypothesis")
    return mechanism
