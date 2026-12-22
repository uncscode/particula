"""Match Particula product and identity hypotheses to York MCM records."""

import hashlib
import json
import re
from copy import deepcopy
from functools import cache
from importlib.resources import files
from pathlib import Path

from particula.dynamics.chemistry.catalog.reservoir import GasTerm
from particula.dynamics.chemistry.mechanism import MCM_SPECIES_PREFIX

FORMAT = "particula.mcm-correction-selection/1"
ASSET = "mcm_corrections.json"
SHA256 = "7dfd3b6c37ad902ba0d060e2649f0037efc6b0075422d189c37f1368b5314784"
# Keep the six product hypotheses and their replay digests immutable.
SPECIES_ASSET = "mcm_species_corrections.json"
SPECIES_SHA256 = (
    "07650d7c7b1a49d434e8f96c6adeac8870ea9cd9eb3ff0d119a9fa1a7ee46b98"
)
PERACID_ASSET = "mcm_peracid_corrections.json"
PERACID_SHA256 = (
    "81a5ffc871ef9fdeb7b3ef508f82a15d3126527a91a47417a62d089bd90ecbad"
)
NITROLACTONE_ASSET = "mcm_nitrolactone_corrections.json"
NITROLACTONE_SHA256 = (
    "927f5043acc897b1432a5ce789bd187672a88f63f1dac0857c65a91d35ddefb6"
)
EPOXIDE_ASSET = "mcm_epoxide_corrections.json"
EPOXIDE_SHA256 = (
    "49f6aa8a8b2b5568554051e392372371b659220004da53ea59ab9b86a2152e16"
)


def database_bytes():
    """Read the same checked sidecar in a source checkout and a wheel."""
    data = files(__package__).joinpath(ASSET).read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("MCM correction database checksum mismatch")
    return data


def _identity_bytes(asset, digest):
    data = files(__package__).joinpath(asset).read_bytes()
    if (
        hashlib.sha256(data).hexdigest() != digest
        or json.loads(data)["source_pins_sha256"] != SHA256
    ):
        raise ValueError("MCM species correction database checksum mismatch")
    return data


def species_bytes():
    """Check the first four identities against the original source pins."""
    return _identity_bytes(SPECIES_ASSET, SPECIES_SHA256)


def peracid_bytes():
    """Check the two geometry-unspecified peracids independently."""
    return _identity_bytes(PERACID_ASSET, PERACID_SHA256)


def nitrolactone_bytes():
    """Check the four alkoxy oxidations and their diagnostic OH losses."""
    return _identity_bytes(NITROLACTONE_ASSET, NITROLACTONE_SHA256)


def epoxide_bytes():
    """Check the ten alternate alkoxy reactants for epoxide cleavage."""
    return _identity_bytes(EPOXIDE_ASSET, EPOXIDE_SHA256)


@cache
def _database():
    return json.loads(database_bytes())


@cache
def uptake_prefixes() -> tuple[str, ...]:
    """Guard oxygen uptake even for a detached ID from an older digest."""
    return tuple(
        f"{_prefix(edit)}{edit['id']}@"
        for edit, _, _ in _entries()
        if edit["oxygen_stoichiometry"] < 0
    )


def _prefix(edit):
    return MCM_SPECIES_PREFIX if "species_change" in edit else "mcm-correction:"


def _identities(data):
    """Replace one identity on its specified side of a single channel."""
    for edit in data["corrections"]:
        change = edit["species_change"]
        new = change["proposed"]
        # The earlier sidecars only replace products. Keep their lock
        # fields intact when introducing distinct starting isomers.
        reactant = change.get("role") == "reactant"
        side = edit["reactants" if reactant else "products"].copy()
        if side.pop(change["source"]["name"]) != 1:
            raise ValueError("expected one molecule for identity replacement")
        side[new["name"]] = 1
        option = dict(
            edit,
            proposed_products=edit["products"].copy() if reactant else side,
            added_elements={new["name"]: new["elements"]},
        )
        if reactant:
            option["proposed_reactants"] = side
        yield option
        for loss in edit.get("losses", ()):
            yield dict(
                loss,
                id="mcm-3.3.1-" + loss["label"],
                formation_id=edit["id"],
                species_change=change,
                oxygen_stoichiometry=0,
                references=edit["references"],
                rationale=loss["blocked_reason"],
            )


@cache
def _entries():
    """Keep each entry with its own version and immutable replay digest."""
    base = _database()
    entries = [(edit, base, SHA256) for edit in base["corrections"]]
    for data, digest in (
        (json.loads(species_bytes()), SPECIES_SHA256),
        (json.loads(peracid_bytes()), PERACID_SHA256),
        (json.loads(nitrolactone_bytes()), NITROLACTONE_SHA256),
        (json.loads(epoxide_bytes()), EPOXIDE_SHA256),
    ):
        entries.extend((edit, data, digest) for edit in _identities(data))
    return entries


def _match(record):
    """Allow relabeled advisory matches, never activate from a label."""
    if record["source"] != "mcm":
        return None
    for edit, data, digest in _entries():
        if (
            record["reactants"] == edit["reactants"]
            and record["products"] == edit["products"]
            and "".join(record["expression"].split()) == edit["expression"]
        ):
            return edit, data, digest
    return None


def _file_issue(supplied, expected, mechanism):
    """Validate local filenames and the complete named recipe separately."""
    if not isinstance(supplied, list) or not all(
        isinstance(f, dict) for f in supplied
    ):
        return "Expected a list of York file records"
    if supplied == expected and mechanism != "complete":
        return "Expected the complete mechanism for the mcm-full recipe"
    names = [f.get("name") for f in supplied]
    if (
        any(
            not isinstance(name, str)
            or name in ("", ".", "..")
            or "\x00" in name
            or "\\" in name
            or Path(name).name != name
            for name in names
        )
        or len(set(names)) != len(names)
        or names[1:] != sorted(names[1:])
    ):
        return "Expected distinct basenames and sorted companion files"
    digests = [f.get("sha256") for f in supplied]
    missing = [f["name"] for f in expected if f["sha256"] not in digests]
    if missing:
        return "Missing or changed York files: " + ", ".join(missing)
    if (
        len(supplied) != len(expected)
        or digests[0] != expected[0]["sha256"]
        or (
            supplied != expected
            and any(set(f) != {"name", "sha256"} for f in supplied)
        )
    ):
        return "Expected only the complete York KPP and both companions"
    return ""


def _direct_issue(record, manifest, edit):
    """Check complete York bytes, parsed evidence and local snapshot ID."""
    from particula.dynamics.chemistry.catalog.store import _fingerprint, _json

    data = _database()
    expected = data["files"]
    supplied = manifest["files"]
    mechanism = manifest.get("mechanism")
    if not isinstance(mechanism, str) or not re.fullmatch(
        r"[\w.-]+", mechanism
    ):
        return "Expected a valid MCM mechanism name"
    if issue := _file_issue(supplied, expected, mechanism):
        return issue
    if (
        manifest.get("release") != "3.3.1"
        or manifest.get("aerosol") is not None
    ):
        return "Use --release 3.3.1 without --aerosol for the York files"
    identity = dict(
        source="mcm",
        release="3.3.1",
        mechanism=mechanism,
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
    match = _match(record)
    if match is None:
        return {}
    edit, data, digest = match
    issue = _issue(record, manifest, edit)
    if reason := edit.get("blocked_reason"):
        issue = f"{issue.rstrip('.')}. {reason}" if issue else reason
    option = dict(
        **deepcopy(edit),
        status="Diagnostic loss" if "formation_id" in edit else data["status"],
        version=data["version"],
        database_sha256=digest,
        archive=data["archive"],
        issue=issue,
    )
    if "species_change" in edit:
        option["scope"] = data["scope"]
        option["mass_basis"] = data["mass_basis"]
        option["source_pins_sha256"] = data["source_pins_sha256"]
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
    """Compile a detached channel change, then add any material-only O2."""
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
        reactants=edit.get("proposed_reactants", record["reactants"]),
        products=edit["proposed_products"],
        metadata=dict(
            metadata, elements=metadata["elements"] | edit["added_elements"]
        ),
    )
    term = _oxygen(edit)
    reaction, species, order = _stoichiometry(effective, False, term)
    source = record.get("source_id", record["id"])
    # KPP labels are free text. Keep the correction outside the source ID.
    if "species_change" in edit:
        proposed = edit["species_change"]["proposed"]
        species["gas:" + proposed["name"]]["molar_mass_kg_per_mol"] = proposed[
            "molar_mass_kg_per_mol"
        ]
    reaction["id"] = (
        f"{_prefix(edit)}{identifier}@{edit['database_sha256']}/{source}"
    )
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
