"""Regression and corruption checks for the offline singleton inventory."""

import hashlib
import json
import socket
from collections import Counter

import pytest
from scripts import audit_chemistry_catalog as audit


def test_offline_inventory(tmp_path, monkeypatch):
    """Replay the committed bytes and check the emitted rows independently."""

    def offline(*args, **kwargs):
        pytest.fail("unexpected network access")

    monkeypatch.setattr(socket, "getaddrinfo", offline)
    monkeypatch.setattr(socket.socket, "connect", offline)
    cache = tmp_path / "user.db"
    monkeypatch.setenv("PARTICULA_CHEM_CATALOG", str(cache))
    output = tmp_path / "inventory"
    audit.audit(output)
    assert not cache.exists()
    with pytest.raises(FileExistsError):
        audit.audit(output)
    summary = json.loads((output / "summary.json").read_bytes())
    assert summary["version"] == "1.0.0"
    assert len(summary["configurations"]) == 10
    assert summary["configurations"]["mcm-full"]["default"] == 2152
    assert summary["configurations"]["pmcamx-soap"]["rejected"] == 71
    data = output / "records.jsonl"
    with data.open("rb") as stream:
        assert (
            hashlib.file_digest(stream, "sha256").hexdigest()
            == summary["records_sha256"]
        )
    counts: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    keys = set()
    with data.open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            keys.add((row["snapshot"], row["id"]))
            counts[row["outcome"]] += 1
            if row["outcome"] == "rejected":
                reasons[row["first_diagnostic"]] += 1
            for stage in (
                "source_import",
                "binding",
                "integration",
                "physical_validation",
            ):
                assert row[stage] == "untested"
            for path, ident in (
                ("source_fields", "source_id"),
                ("preconverted", "id"),
            ):
                default = row[path]["default"]
                retry = row[path]["close_oxygen"]
                if row["outcome"] == "default":
                    assert default == {"status": "passed", "error": None}
                    assert retry == {"status": "untested", "error": None}
                    assert row["first_diagnostic"] is None
                else:
                    assert default == {
                        "status": "rejected",
                        "error": f"{row[ident]}: {row['first_diagnostic']}",
                    }
                    if row["outcome"] == "oxygen_only":
                        assert "--close-oxygen" in default["error"]
                        assert retry == {"status": "passed", "error": None}
                    else:
                        assert retry == default
    assert len(keys) == 19655
    assert counts == {"default": 2304, "oxygen_only": 7, "rejected": 17344}
    assert (
        reasons.pop("source equation requires an external material budget")
        == 8946
    )
    assert reasons.pop("requires source rate expression or forcing") == 3727
    assert reasons.pop("requires a source photolysis frequency") == 3086
    assert sum(reasons.values()) == 1585


@pytest.fixture
def selected():
    """Read a small real snapshot without changing any pinned bytes."""
    data = audit.builder.DATA
    snapshot = json.loads((data / "snapshots.json").read_bytes())["e3sm"]
    records = []
    for line in (data / "e3sm.jsonl").read_bytes().splitlines():
        record = json.loads(line)
        records.append(
            dict(
                record,
                id=f"{snapshot['id']}/{record['label']}",
                snapshot=snapshot["id"],
                source=snapshot["source"],
            )
        )
    audit._check_records(snapshot, records)
    return snapshot, records


def test_replay_preserves_numeric_types(selected, tmp_path, monkeypatch):
    """Changing JSON 1 to 1.0 passes object equality but breaks lock reuse."""
    snapshot, _ = selected
    catalog = audit.ChemistryCatalog(tmp_path / "catalog.db")
    with catalog._db() as db:
        audit.bundle._install_snapshot(
            db, snapshot, (audit.builder.DATA / "e3sm.jsonl").read_bytes()
        )
    export = audit.ChemistryCatalog.export

    def alter_replay(self, identifiers, output, **kwargs):
        export(self, identifiers, output, **kwargs)
        payload = json.loads(output.read_bytes())
        record = next(
            r for r in payload["reactions"] if r["label"] == "lno3_no"
        )
        reactants = record["mechanism"]["reactions"][0]["reactants"]
        reactants["gas:NO"] = 1.0
        assert payload == json.loads(output.read_bytes())
        output.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(
            ValueError, match="selection lock checksum mismatch"
        ):
            export(
                self,
                [],
                tmp_path / "reuse.json",
                target="lock",
                lock_path=output,
            )

    monkeypatch.setattr(audit.ChemistryCatalog, "export", alter_replay)
    with pytest.raises(ValueError, match="lock round trip failed"):
        audit._selection(catalog, snapshot, tmp_path)


def test_altered_record(selected):
    """Detect a changed coefficient even if counts and identities survive."""
    snapshot, records = selected
    record = next(r for r in records if r["kinetics"])
    record["kinetics"][0] *= 2
    with pytest.raises(ValueError, match="digest mismatch"):
        audit._check_records(snapshot, records)
    with pytest.raises(ValueError, match="revision mismatch"):
        audit._source_record(record, snapshot)


def test_missing_record(selected):
    """Stop if one selected record disappears."""
    snapshot, records = selected
    with pytest.raises(ValueError, match="missing or extra"):
        audit._check_records(snapshot, records[:-1])


def test_duplicate_identity(selected):
    """Reject substitution of a duplicate even with an unchanged count."""
    snapshot, records = selected
    records[-1] = records[0]
    with pytest.raises(ValueError, match="duplicate identity"):
        audit._check_records(snapshot, records)


def test_stale_preconversion(selected):
    """The source compiler must detect a fabricated release rejection."""
    snapshot, records = selected
    record = next(
        r for r in records if r["mechanism"] and not r["requires_closed_oxygen"]
    )
    record.update(
        mechanism=None, native_issue="requires a prescribed reservoir"
    )
    with pytest.raises(ValueError, match="source and release disagree"):
        audit._row("e3sm", record, snapshot)


def test_unclassified_rejection(selected):
    """An empty error cannot enter the residual diagnostic count."""
    _, records = selected
    records[0].update(mechanism=None, native_issue="")
    with pytest.raises(ValueError, match="unclassified rejection"):
        audit._probe(records[0])


def test_version_drift(tmp_path, monkeypatch):
    """A different version must fail without leaving a partial report."""
    monkeypatch.setattr(audit.builder, "DATA", tmp_path)
    (tmp_path / "VERSION").write_text("1.0.1")
    with pytest.raises(ValueError, match="expected chemistry catalog"):
        audit.audit(tmp_path / "report")
    assert not (tmp_path / "report").exists()
