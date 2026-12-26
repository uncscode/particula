"""Cache source bytes, reviewed chemistry records, and immutable selections."""

import hashlib
import json
import os
import re
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from particula.dynamics.chemistry.catalog import camx, cmc, corrections
from particula.dynamics.chemistry.catalog.native import (
    channel_diagnostic,
    locked_mechanism,
)
from particula.dynamics.chemistry.catalog.readers import (
    SOURCES,
    labeled,
    mozart,
    ro2_members,
)
from particula.dynamics.chemistry.catalog.reservoir import (
    RESERVOIR_LOCK_FORMAT,
    discovery,
    locked_term,
    select_term,
)
from particula.dynamics.chemistry.catalog.sources import recipes
from particula.dynamics.chemistry.mechanism import _unique

IMPORT_VERSION = 5
# Version 5 owns the released bytes. Custom gas decks can retain additional
# header evidence under fresh IDs without reinterpreting cached selections.
# Reserve the previous local encoding (6) that omitted secondary links.
LOCAL_DECK_VERSION = IMPORT_VERSION + 2
LOCK_FORMAT = "particula.chemical-selection/1"
NATIVE_LOCK_FORMAT = "particula.chemical-selection/2"


def _json(data):
    return json.dumps(
        data, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _fingerprint(data):
    return _digest(_json(data).encode())


def _soap_source(source, text):
    return source == "pmcamx" and re.search(
        r"^\s*subroutine\s+soachem\(", text, re.I | re.M
    )


def _recipe_files(source):
    primary, *companions = recipes()[source]["files"]
    return [primary, *sorted(companions, key=lambda f: f["name"])]


def _read_entries(source, text, digest, companions, *, local_deck):
    if source in {"waccm", "e3sm"}:
        return mozart(text)
    if source in {"mcm", "wrf-chem", "cmaq"}:
        return labeled(text, source, companions)
    if _soap_source(source, text):
        return camx.soap(text, digest)
    texts = [data.decode("utf-8-sig") for data in companions]
    maps = [m for content in texts if (m := camx.equations(content))]
    expected = (
        {"camx": "1", "pmcamx": "7"}.get(source)
        if digest in camx.TITRATION_DECKS[source]
        else None
    )
    tables = cmc.read_cmc(texts, expected)
    if len(maps) > 1 or (maps and tables):
        raise ValueError("provide one matching CAMx mechanism listing")
    return camx.rate_deck(
        text,
        source,
        digest,
        maps[0] if maps else {},
        tables,
        retain_photo=local_deck,
    )


def _revision(entry, record, files, manifest):
    model = {
        k: v
        for k, v in record.items()
        if k not in {"label", "line", "equation", "expression"}
    }
    if (
        not entry.kinetics
        or not entry.reactants
        or not entry.products
        or entry.metadata.get("annotated_equation")
    ):
        model.update(equation=entry.equation, expression=entry.expression)
    expressions = (
        entry.expression,
        *entry.metadata.get("rate_definitions", {}).values(),
    )
    uses_pool = "RO2" in manifest and any(
        re.search(r"\bRO2\b", expr, re.I) for expr in expressions
    )
    if entry.reason or uses_pool:
        model["companions"] = [f["sha256"] for f in files[1:]]
    if uses_pool:
        model["RO2"] = manifest["RO2"]
    return _fingerprint(model)


def _inputs(path, companions, origins):
    paths = [
        Path(path),
        *sorted(map(Path, companions), key=lambda p: p.name),
    ]
    if len({p.name for p in paths}) != len(paths):
        raise ValueError("source and companion basenames must be distinct")
    payloads = [p.read_bytes() for p in paths]
    files = [
        {"name": p.name, "sha256": _digest(data)}
        for p, data in zip(paths, payloads, strict=True)
    ]
    if origins:
        origin_map = {item["name"]: item for item in origins}
        for item in files:
            origin = origin_map[item["name"]]
            if origin["sha256"] != item["sha256"]:
                raise ValueError(f"source digest mismatch for {item['name']}")
            item.update(origin)

    return paths, payloads, files


def _selection_ids(identifiers, close_oxygen):
    """Validate the policy and canonicalize IDs before any database read."""
    if isinstance(identifiers, str):
        identifiers = [identifiers]
    try:
        ids = list(identifiers)
    except TypeError as exc:
        raise ValueError("expected reaction or snapshot IDs") from exc
    if not all(isinstance(i, str) and i.strip() for i in ids):
        raise ValueError("expected nonempty catalog IDs")
    if type(close_oxygen) is not bool:
        raise ValueError("close_oxygen must be a boolean")
    return sorted(set(ids))


class ChemistryCatalog:
    """Import local files once and query the resulting persistent records."""

    def __init__(self, path=None, *, read_only=False):
        """Use read_only=True to skip creation and open SQLite read-only."""
        default = (
            Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
            / "particula"
            / "chemistry.sqlite3"
        )
        self.path = Path(
            path or os.environ.get("PARTICULA_CHEM_CATALOG", default)
        )
        self._read_only = read_only
        if read_only:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            # Reserve the writer before inspecting existing tables. Two
            # openers cannot both upgrade read locks on a partial schema.
            db.executescript("""
                BEGIN IMMEDIATE;
                CREATE TABLE IF NOT EXISTS files(
                   digest TEXT PRIMARY KEY, data BLOB NOT NULL);
                CREATE TABLE IF NOT EXISTS active_release_snapshots(
                   id TEXT PRIMARY KEY);
                CREATE TABLE IF NOT EXISTS snapshots(
                   id TEXT PRIMARY KEY, manifest TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS reactions(
                   id TEXT PRIMARY KEY, snapshot TEXT NOT NULL,
                   source TEXT NOT NULL, record TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS by_snapshot ON reactions(snapshot);
                CREATE TABLE IF NOT EXISTS terms(
                   species TEXT, role TEXT, id TEXT,
                   PRIMARY KEY(species, role, id));
                CREATE INDEX IF NOT EXISTS by_term_id ON terms(id);
                COMMIT;
                """)

    @contextmanager
    def _db(self):
        if self._read_only and not self.path.is_file():
            raise FileNotFoundError(
                f"missing chemistry catalog at {self.path}. "
                "Use particula chem fetch or particula chem import. "
                "For a saved selection use particula chem requirements "
                "--lock PATH or requirements(lock_path=...) in Python."
            )
        path = (
            self.path.resolve().as_uri() + "?mode=ro"
            if self._read_only
            else self.path
        )
        with (
            closing(
                sqlite3.connect(path, uri=self._read_only, timeout=60)
            ) as db,
            db,
        ):
            yield db

    def source_bytes(self, digest):
        """Read a cached upstream file by its SHA-256 digest."""
        with self._db() as db:
            row = db.execute(
                "SELECT data FROM files WHERE digest=?", (digest,)
            ).fetchone()
        return row[0] if row else None

    def fetch(self, recipe=None, *, catalog_version=None):
        """Fetch catalog records for offline search and export.

        Args:
            recipe: Optional source key such as `waccm`. Omitting the key
                downloads the latest stable chemistry catalog release.
            catalog_version: Exact catalog data version, such as ``1.0.0``,
                when fetching the prebuilt artifact.

        Returns:
            The release manifest for a prebuilt catalog, or the immutable
            snapshot ID for a named source import. For MCM, inspect
            proposals with `corrections(snapshot=snapshot_id)`.
        """
        if recipe is None:
            from particula.dynamics.chemistry.catalog.bundle import (
                install_release,
            )

            return install_release(self, catalog_version)
        if catalog_version is not None:
            raise ValueError("catalog_version applies only to release fetches")

        from particula.dynamics.chemistry.catalog.sources import fetch

        return fetch(self, recipe)

    def import_file(
        self,
        source,
        path,
        *,
        release,
        mechanism,
        companions=(),
        aerosol=None,
        origins=(),
    ):
        """Pin a source and optional companion files and return a snapshot ID.

        For MCM, use `corrections(snapshot=snapshot_id)` to inspect proposed
        product and species changes. Import never applies a correction.
        """
        if source not in SOURCES:
            raise ValueError(f"unknown source {source!r}")
        if not all(re.fullmatch(r"[\w.-]+", v) for v in (release, mechanism)):
            raise ValueError(
                "release and mechanism require names using letters, "
                "numbers, dots, underscores or hyphens"
            )
        paths, payloads, files = _inputs(path, companions, origins)
        text = payloads[0].decode("utf-8-sig")
        local_deck = (
            source in camx.TITRATION_DECKS
            and not _soap_source(source, text)
            and files != _recipe_files(source)
        )
        manifest = dict(
            source=source,
            release=release,
            mechanism=mechanism,
            aerosol=aerosol,
            files=files,
            importer_version=LOCAL_DECK_VERSION
            if local_deck
            else IMPORT_VERSION,
        )
        snap = f"{source}:{mechanism}@{_fingerprint(manifest)}"
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute(
                "SELECT 1 FROM snapshots WHERE id=?", (snap,)
            ).fetchone():
                return snap
            if source == "mcm":
                manifest["RO2"] = ro2_members(text)
            for f, data in zip(files, payloads, strict=True):
                db.execute(
                    "INSERT OR IGNORE INTO files VALUES (?,?)",
                    (f["sha256"], data),
                )
            count = 0
            for entry in _read_entries(
                source,
                text,
                files[0]["sha256"],
                payloads[1:],
                local_deck=local_deck,
            ):
                record = entry.record()
                rid = f"{snap}/{entry.label}"
                record.update(
                    id=rid,
                    snapshot=snap,
                    source=source,
                    revision=_revision(entry, record, files, manifest),
                )
                try:
                    db.execute(
                        "INSERT INTO reactions VALUES (?,?,?,?)",
                        (rid, snap, source, _json(record)),
                    )
                except sqlite3.IntegrityError as exc:
                    raise ValueError(
                        f"duplicate source label {entry.label}"
                    ) from exc
                for role, terms in (
                    ("reactant", entry.reactants),
                    ("product", entry.products),
                    ("product", entry.metadata.get("product_bins", ())),
                ):
                    db.executemany(
                        "INSERT OR IGNORE INTO terms VALUES (?,?,?)",
                        ((s, role, rid) for s in terms),
                    )
                count += 1
            if not count:
                raise ValueError(
                    f"no {source} reactions found in {paths[0].name}"
                )
            manifest["count"] = count
            db.execute(
                "INSERT INTO snapshots VALUES (?,?)", (snap, _json(manifest))
            )
        return snap

    def search(self, *, species=None, source=None, role=None, snapshot=None):
        """Search exact source species and roles across imported snapshots."""
        if role and role not in {"reactant", "product"}:
            raise ValueError("role must be reactant or product")
        # Updated readers can index the same byte-identical case differently.
        # Keep older snapshots addressable while showing the latest parse once.
        query = """
            WITH versions AS (
                SELECT id, ROW_NUMBER() OVER (
                    PARTITION BY json_remove(manifest, '$.importer_version',
                        '$.count', '$.RO2')
                    ORDER BY json_extract(manifest,'$.importer_version') DESC
                ) AS rank FROM snapshots s
                WHERE NOT EXISTS (SELECT 1 FROM snapshots original WHERE
                    original.id=json_extract(s.manifest,'$.source_snapshot'))
                AND (json_type(s.manifest,'$.source_snapshot') IS NULL
                     OR s.id IN (SELECT id FROM active_release_snapshots)
                     OR NOT EXISTS (SELECT 1 FROM active_release_snapshots))
            )
            SELECT record FROM reactions r
            WHERE (:source IS NULL OR r.source=:source)
            AND ((:snapshot IS NULL AND r.snapshot IN
                  (SELECT id FROM versions WHERE rank=1))
                 OR r.snapshot=:snapshot)
            AND ((:species IS NULL AND :role IS NULL) OR EXISTS (
                SELECT 1 FROM terms t WHERE t.id=r.id
                AND (:species IS NULL OR t.species=:species)
                AND (:role IS NULL OR t.role=:role)))
            ORDER BY r.id
        """
        if snapshot is not None and species is not None and role is not None:
            # A pinned snapshot bypasses version ranking. Look up the exact
            # term in the (species, role, id) index before reading records.
            query = """
                SELECT record FROM reactions r
                WHERE r.id IN (
                    SELECT id FROM terms WHERE species=:species AND role=:role
                )
                AND r.snapshot=:snapshot
                AND (:source IS NULL OR r.source=:source)
                ORDER BY r.id
            """
        with self._db() as db:
            rows = db.execute(
                query,
                dict(
                    source=source, species=species, role=role, snapshot=snapshot
                ),
            )
            result = []
            for (data,) in rows:
                record = json.loads(data)
                result.append(
                    {
                        k: record[k]
                        for k in (
                            "id",
                            "label",
                            "equation",
                            "source",
                            "revision",
                        )
                    }
                )
            return result

    def show(self, identifier):
        """Inspect source parameters, provenance and export diagnostics."""
        with self._db() as db:
            row = db.execute(
                "SELECT manifest FROM snapshots WHERE id=?", (identifier,)
            ).fetchone()
            if row:
                return dict(id=identifier, **json.loads(row[0]))
            row = db.execute(
                "SELECT record,manifest FROM reactions JOIN snapshots "
                "ON snapshots.id=reactions.snapshot WHERE reactions.id=?",
                (identifier,),
            ).fetchone()
        if not row:
            raise ValueError(f"unknown catalog ID: {identifier}")
        r = json.loads(row[0])
        manifest = json.loads(row[1])
        native, issue = channel_diagnostic(r)
        return dict(
            **r,
            provenance=manifest,
            **discovery(r, manifest),
            **corrections.discovery(r, manifest),
            export_issue=issue,
            native_reaction=native,
            implementation=None
            if issue
            else (
                "particula.dynamics.chemistry.mechanism.ReactionMechanism.bind"
            ),
        )

    def corrections(self, *, snapshot=None, product=None):
        """List proposed MCM edits, including advisory matches.

        Filter by snapshot ID or proposed product name. Species changes
        also match the original product name. Diagnostic losses appear only
        when no product filter is supplied.
        The result pairs each source ID with its correction_option. An empty
        issue permits isolated selection by the option's id.
        """
        with self._db() as db:
            rows = db.execute(
                "SELECT record FROM reactions WHERE source='mcm' "
                "AND (? IS NULL OR snapshot=?) ORDER BY id",
                (snapshot, snapshot),
            )
            hits = [
                r["id"]
                for (row,) in rows
                if corrections._match(r := json.loads(row))
            ]
        result = []
        for rid in hits:
            option = self.show(rid)["correction_option"]
            if product is not None and "formation_id" in option:
                continue
            if (
                product is None
                or product in option["proposed_products"]
                or (
                    "species_change" in option and product in option["products"]
                )
                or (product == "O2" and option["oxygen_stoichiometry"] > 0)
            ):
                result.append(dict(id=rid, correction_option=option))
        return result

    def selection(
        self,
        identifiers,
        *,
        close_oxygen=False,
        reservoir=None,
        correction=None,
    ):
        """Pin source records once per ID, including unsupported channels.

        Use requirements to review joint constraints before native export.
        The fingerprint covers source revisions and any explicit policy.
        Set reservoir to the exact gas name offered by show() for an
        isolated channel. The study still supplies the gas inventory.
        Use correction for one exact proposed product or species edit.
        """
        ids = _selection_ids(identifiers, close_oxygen)
        records = {}
        manifests = {}
        with self._db() as db:
            for ident in ids:
                rows = db.execute(
                    "SELECT record FROM reactions WHERE id=? OR snapshot=? "
                    "ORDER BY id",
                    (ident, ident),
                ).fetchall()
                if not rows:
                    raise ValueError(f"unknown catalog ID: {ident}")
                for (data,) in rows:
                    r = json.loads(data)
                    records[r["id"]] = r
                    s = r["snapshot"]
                    if s not in manifests:
                        manifests[s] = json.loads(
                            db.execute(
                                "SELECT manifest FROM snapshots WHERE id=?",
                                (s,),
                            ).fetchone()[0]
                        )
        if not records:
            raise ValueError("select at least one reaction")
        lock = dict(
            format=NATIVE_LOCK_FORMAT
            if any("mechanism" in r for r in records.values())
            else LOCK_FORMAT,
            close_oxygen=close_oxygen,
            snapshots=dict(sorted(manifests.items())),
            reactions=[records[k] for k in sorted(records)],
        )
        if correction is not None:
            if reservoir is not None:
                raise ValueError("correction cannot accompany --reservoir")
            lock = corrections.select(lock, correction)
        elif reservoir is not None:
            term = select_term(lock, reservoir)
            lock.update(
                format=RESERVOIR_LOCK_FORMAT, reservoir=term.declaration()
            )
        return dict(**lock, sha256=_fingerprint(lock))

    def _selection(
        self,
        identifiers,
        lock_path,
        close_oxygen,
        reservoir=None,
        correction=None,
    ):
        if lock_path is not None:
            if correction is not None:
                raise ValueError("select --correction when creating the lock")
            if reservoir is not None:
                raise ValueError("select --reservoir when creating the lock")
            if not lock_path:
                raise ValueError("expected a lock path")
            if _selection_ids(identifiers, close_oxygen):
                raise ValueError("select IDs or supply one lock")
            lock = json.loads(
                Path(lock_path).read_text(encoding="utf-8"),
                object_pairs_hook=_unique,
            )
            if not isinstance(lock, dict) or lock.get("format") not in (
                LOCK_FORMAT,
                NATIVE_LOCK_FORMAT,
                RESERVOIR_LOCK_FORMAT,
                corrections.FORMAT,
            ):
                raise ValueError("unsupported lock format")
            checksum = lock.pop("sha256", None)
            if checksum != _fingerprint(lock):
                raise ValueError("selection lock checksum mismatch")
            lock["sha256"] = checksum
            if corrections.locked_correction(lock) is None:
                locked_term(lock)
        else:
            lock = self.selection(
                identifiers,
                close_oxygen=close_oxygen,
                reservoir=reservoir,
                correction=correction,
            )
        if lock_path and close_oxygen and not lock.get("close_oxygen"):
            raise ValueError("select --close-oxygen when creating the lock")
        return lock

    def requirements(
        self,
        identifiers=(),
        *,
        lock_path=None,
        close_oxygen=False,
        reservoir=None,
        correction=None,
    ) -> dict:
        """Describe box inputs and unresolved science before native export.

        Args:
            identifiers: Reaction and/or snapshot IDs. Repetitions select
                the same record once, as in export.
            lock_path: Replay a saved selection instead of selecting IDs.
                No database is needed with read_only=True.
            close_oxygen: Request the explicit evolving O2 convention for
                eligible titrations. Cannot change a saved assumption.
            correction: Proposed correction ID from corrections(). Select
                one channel without other policies when creating a lock.
                Species edits require a lock and bind_closed_box.
            reservoir: Exact omitted gas name from the isolated channel's
                reservoir_option. Supply only when selecting IDs.

        Returns:
            A detached, versioned JSON-compatible mapping of source evidence,
            input specifications, affected channels, pathway conflicts and
            source_conflicts (local identities, repeated laws, revisions,
            pools and schemes).
            No binding, integration or scientific validation is performed.

        Raises:
            ValueError: For invalid IDs, lock contents or oxygen policy.
            FileNotFoundError: If the requested lock or read-only catalog
                does not exist.
        """
        return self._inspect(
            identifiers, lock_path, close_oxygen, reservoir, correction
        )[1]

    def _inspect(
        self,
        identifiers,
        lock_path,
        close_oxygen,
        reservoir=None,
        correction=None,
    ):
        """Inspect and retain the same selection for offline binding."""
        from particula.dynamics.chemistry.catalog.requirements import report

        try:
            lock = self._selection(
                identifiers, lock_path, close_oxygen, reservoir, correction
            )
            # Use the same nested key order as the selection fingerprint.
            lock = json.loads(_json(lock))
            return lock, report(lock)
        except (
            KeyError,
            TypeError,
            AttributeError,
            IndexError,
            OverflowError,
        ) as exc:
            if lock_path is None:
                raise
            raise ValueError(f"cannot inspect selection lock: {exc}") from exc

    def export(
        self,
        identifiers,
        output,
        *,
        target="native",
        lock_path=None,
        close_oxygen=False,
        reservoir=None,
        correction=None,
    ):
        """Write a study selection lock or an executable native mechanism.

        Args:
            identifiers: Reaction or snapshot IDs to select. Pass an empty
                sequence when replaying a lock.
            output: Destination for the JSON lock or native JSON/YAML file.
                A successful export atomically replaces this file.
            target: Use ``"lock"`` to preserve the source records and oxygen
                assumption, or ``"native"`` to assemble the native channels.
            lock_path: Path to a saved selection lock. Replay uses the oxygen
                treatment recorded at lock creation.
            close_oxygen: For NO + O₃ → NO₂ + O₂, include O₂ as an evolving
                product when the source omits or prescribes it. Bind the
                resulting mechanism to a gas inventory with an O₂ column.
                Defaults to False. To change a saved assumption, create a
                new lock from the source IDs.
            correction: Proposed correction ID from corrections(). Select
                one channel without other policies when creating a lock.
                Species edits require a lock and bind_closed_box.
            reservoir: Select an isolated reviewed omitted gas by exact
                name. The lock records the term and its evidence. Choose
                evolving or prescribed ownership separately in GasChemistry.
                Oxygen uptake requires target="lock" and explicit acceptance
                of excess O2 when binding the box.

        Raises:
            ValueError: If the selection, lock, or target is invalid, or a
                selected channel cannot be represented by the native solver.
        """
        if target not in {"lock", "native"}:
            raise ValueError("target must be lock or native")
        dest = Path(output)
        if dest.resolve() == self.path.resolve() or (
            lock_path and dest.resolve() == Path(lock_path).resolve()
        ):
            raise ValueError(
                "destination must differ from the catalog and input lock"
            )
        mechanism = None
        if target == "native":
            from particula.dynamics.chemistry.catalog.requirements import (
                assembly_error,
            )

            lock, report = self._inspect(
                identifiers, lock_path, close_oxygen, reservoir, correction
            )
            issue = assembly_error(report, binding=False)
            if issue:
                raise ValueError(issue[1])
            mechanism = locked_mechanism(lock)
        else:
            lock = self._selection(
                identifiers, lock_path, close_oxygen, reservoir, correction
            )
        with NamedTemporaryFile(
            dir=dest.parent, suffix=dest.suffix, delete=False
        ) as f:
            tmp = Path(f.name)
        try:
            if mechanism:
                mechanism.save(tmp)
            else:
                tmp.write_text(
                    json.dumps(lock, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
