"""Exercise isolated catalog routes and corrupt the native CPU evidence."""

import hashlib
import json
from collections import Counter

import pytest
from particula.dynamics.chemistry.binding import MolarKinetics
from particula.dynamics.chemistry.catalog import ChemistryCatalog, requirements
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from scripts import assess_catalog_singletons as sweep
from scripts import audit_chemistry_catalog as audit


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    """Use the offline release, including its exact singleton lock digests."""
    work = tmp_path_factory.mktemp("release")
    catalog = ChemistryCatalog(work / "db")
    return catalog, audit._install(catalog, work / "assets")


def _case(release, work, key, label):
    catalog, snapshots = release
    snapshot = snapshots[key]
    rid = snapshot["id"] + "/" + label
    (record,) = catalog.selection([rid])["reactions"]
    return sweep._singleton(
        catalog,
        ChemistryCatalog(work / "empty"),
        work,
        key,
        record,
        audit._row(key, record, snapshot),
    )


@pytest.mark.parametrize(
    ("key", "label", "basis", "route"),
    [
        ("mcm-full", "3633", "first order", "default"),
        ("mcm-full", "13490", "equal reactants", "default"),
        ("waccm", "OH_OH", "self reaction", "default"),
        ("waccm", "O1D_O2b", "regenerated reactant", "default"),
        ("mcm", "7", "equal reactants", "oxygen_only"),
        ("camx", "1", "integrated J", "supplied J"),
        ("e3sm", "HO2NO2f", "falloff", "falloff"),
    ],
)
def test_cpu(release, tmp_path, key, label, basis, route):
    """Every analytical family must reach a positive CPU extent."""
    row = _case(release, tmp_path, key, label)
    assert row["basis"] == basis
    result = row["attempts"][-1]
    assert result["route"] == route
    assert result["binding"] == result["integration"] == "passed"
    assert (result["export"] == "rejected") == (
        route in {"supplied J", "falloff"}
    )
    if route == "oxygen_only":
        default, closed = row["attempts"]
        assert default["binding"] == default["export"] == "rejected"
        assert audit.OXYGEN in default["binding_error"]
        assert default["lock_sha256"] != closed["lock_sha256"]
    comparison = result["comparison"]
    actual = comparison["actual"]
    assert actual["extent_mol_m3"] > 0
    assert actual["max_relative_error"] < 2e-8
    assert max(actual["budget_relative_errors"].values()) < 1e-12
    if basis == "self reaction":
        assert actual["final_mol_m3"]["OH"] / actual["initial_mol_m3"][
            "OH"
        ] == pytest.approx(1 / 1.2, rel=2e-8, abs=0)
    if basis == "regenerated reactant":
        assert actual["final_mol_m3"]["O2"] == pytest.approx(
            actual["initial_mol_m3"]["O2"], rel=1e-12, abs=0
        )


@pytest.mark.parametrize(
    ("key", "label", "gap", "blocker"),
    [
        ("mcm", "101", "light", "atom_residual"),
        ("mcm-full", "1000", "peroxy", "partner"),
        ("mcm-full", "9885", "peroxy", "partner"),
        ("e3sm", "uci1", "light", "host_adjustment"),
        ("waccm", "usr_NO2_aer", "particle_exchange", "heterogeneous_uptake"),
        ("pmcamx", "174", "organic_yield", "missing_side"),
        ("pmcamx-soap", "SOAP1", "feedback", "density_scaling"),
        ("pmcamx-soap-alt", "aging-20-19", "organic_yield", "yield_basis"),
    ],
)
def test_rejections(release, tmp_path, key, label, gap, blocker):
    """Secondary needs survive first-error rejection and balanced listings."""
    row = _case(release, tmp_path, key, label)
    (attempt,) = row["attempts"]
    assert row["binding"] == "rejected"
    assert row["integration"] == "not attempted"
    assert "comparison" not in attempt
    assert gap in attempt["gaps"]
    assert blocker in attempt["blockers"]
    assert blocker in attempt["binding_error"]


@pytest.mark.parametrize(
    ("key", "label", "evidence", "light"),
    [
        ("e3sm", "jsoa_a1", "soa_a1", True),
        ("waccm", "jsoa5_a2", "soa5_a2", True),
        ("cmaq", "R073", "ASOATJ", False),
        ("cmaq", "TRP58", "AHOMJ, ATRPNJ", False),
        ("cmaq", "TRP59", "AHOMJ, AHONITJ", False),
        ("wrf-chem", "T031", "usr16(rh,temp)", False),
        ("wrf-chem", "T033", "usr17a(rh,temp)", False),
        ("cmaq", "HET_GLY", "source operator", False),
        ("waccm", "usr_NO2_aer", "provisional routine", False),
        ("waccm", "het1", "label only", False),
    ],
)
def test_particle_questions(release, tmp_path, key, label, evidence, light):
    """Preserve the source clue and distinguish overlapping light flags."""
    (attempt,) = _case(release, tmp_path, key, label)["attempts"]
    gaps = attempt["gaps"]
    assert evidence in gaps["particle_exchange"]
    assert "feedback" in gaps and ("light" in gaps) == light
    assert attempt["binding"] == "rejected"
    assert attempt["integration"] == "not attempted"


@pytest.mark.parametrize(
    ("key", "label"),
    [("e3sm", "vsoag0_oh"), ("waccm", "ISOP_OH_vbs"), ("wrf-chem", "T030")],
)
def test_no_particle_inference(release, tmp_path, key, label):
    """Organic gas products and unrelated host laws do not imply exchange."""
    (attempt,) = _case(release, tmp_path, key, label)["attempts"]
    assert "particle_exchange" not in attempt["gaps"]
    assert "feedback" not in attempt["gaps"]


@pytest.mark.parametrize(
    ("key", "label"),
    [("cmaq", "het1"), ("waccm", "het18"), ("e3sm", "het_other")],
)
def test_bare_heterogeneous_tag(key, label):
    """An unqualified label cannot establish a particle review lead."""
    record = dict(label=label, reactants={}, products={})
    row = dict(dependencies={"photolysis": "absent"}, blockers={})
    assert not sweep._dependencies(key, row, ["heterogeneous"], record)


def test_missing_uptake_blocker(release, tmp_path, monkeypatch):
    """A provisional WACCM routine must retain its reviewed blocker."""
    original = requirements._blockers

    def omit(*args, **kwargs):
        blockers = original(*args, **kwargs)
        blockers.pop("heterogeneous_uptake", None)
        return blockers

    monkeypatch.setattr(requirements, "_blockers", omit)
    with pytest.raises(
        ValueError, match="missing heterogeneous_uptake.*GLYOXAL"
    ):
        _case(release, tmp_path, "waccm", "usr_GLYOXAL_aer")


@pytest.mark.parametrize(
    ("outcome", "policies"),
    [
        ("rejected", [False, False]),
        ("default", []),
        ("default", [False, True]),
        ("default", [0]),
        ("default", [None]),
        ("oxygen_only", [False]),
        ("oxygen_only", [True, False]),
        ("oxygen_only", [False, False]),
        ("oxygen_only", [False, 1]),
        ("oxygen_only", [False, True, True]),
    ],
)
def test_invalid_policy_sequence(tmp_path, outcome, policies):
    """A repeated policy must fail before it can overwrite earlier evidence."""
    row = dict(
        id="one",
        revision="a",
        source_id="b",
        conversion=outcome,
        first_diagnostic="reason",
        attempts=[dict(close_oxygen=policy) for policy in policies],
    )
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected oxygen policies.*one"):
        sweep._verify_rows(path, {"one": dict(row, outcome=outcome)})


@pytest.mark.parametrize(
    ("key", "label", "reason"),
    [
        ("mcm-full", "1000", "missing required RO2 pool"),
        ("camx", "12", "missing source atom ledger"),
    ],
)
def test_shared_omission(release, tmp_path, monkeypatch, key, label, reason):
    """Remove the same obligation from export and binding upstream."""
    original = requirements.report

    def omit(*args, **kwargs):
        report = original(*args, **kwargs)
        if key == "mcm-full":
            report["inputs"] = [
                i for i in report["inputs"] if i["quantity"] != "RO2 pool"
            ]
        else:
            (row,) = report["channels"].values()
            row["source_atom_delta"] = None
        return report

    monkeypatch.setattr(requirements, "report", omit)
    with pytest.raises(ValueError, match=reason + ".*/" + label):
        _case(release, tmp_path, key, label)


@pytest.mark.parametrize(
    ("key", "label", "amount"),
    [
        ("camx", "13", 2),
        ("mcm-full", "998", 1),
        ("waccm", "CH4_OH", -1),
        ("pmcamx", "49", 2),
        ("wrf-chem", "T005", -1),
        ("e3sm", "uci5", None),
        ("mcm", "18", None),
    ],
)
def test_oxygen_inventory(release, tmp_path, key, label, amount):
    """A signed residual never suffices to supply an oxygen lock."""
    catalog, _ = release
    row = _case(release, tmp_path, key, label)
    assert row["binding"] == "rejected"
    lock = catalog.selection([row["id"]])
    (record,) = lock["reactions"]
    entry = sweep._oxygen_record(
        catalog, record, lock["snapshots"][record["snapshot"]], row
    )
    if key == "mcm":
        assert entry is None  # Rate implementation is the first blocker.
    elif amount is None:
        assert "host_adjustment" in entry["default_blockers"]
        assert entry["reservoir"] is None
    else:
        assert entry["source_atom_delta"] == {"O": -2 * amount}
        assert entry["reservoir"]["stoichiometry"] == amount
        assert (
            entry["lock_sha256"]
            == catalog.selection([row["id"]], reservoir="O2")["sha256"]
        )


def _listed_oxygen(row):
    """Count atoms directly from the two MCM sides, including repeats."""
    left, right = (
        Counter(side.split(" + ")) for side in row["equation"].split(" = ")
    )
    atoms = row["metadata"]["elements"]
    assert atoms.keys() == left.keys() | right.keys()
    delta = Counter()
    for name, formula in atoms.items():
        for element, count in formula.items():
            delta[element] += count * (right[name] - left[name])
    if {z for z, count in delta.items() if count} == {"O"}:
        return delta["O"]
    return None


def test_mcm_oxygen_partition(release):
    """Check both decks independently before comparing overlapping entries."""
    catalog, snapshots = release
    complete = {}
    blocked = []
    counts = Counter()
    for key in ("mcm-full", "mcm"):
        sid = snapshots[key]["id"]
        lock = catalog.selection([sid])
        seen = set()
        for row in lock["reactions"]:
            # The two OH + ozone locks predate this screen.
            if (
                row["label"] == "14"
                or row["native_issue"] != sweep.MATERIAL_ISSUE
            ):
                continue
            delta = _listed_oxygen(row)
            if delta is None:
                continue
            rid = row["id"]
            pair = row["equation"], row["expression"]
            assert pair not in seen, rid
            seen.add(pair)
            term = sweep.reviewed_term(row, lock["snapshots"][sid])
            if term is None:
                with pytest.raises(ValueError, match="no reviewed reservoir"):
                    catalog.selection([rid], reservoir="O2")
                blocked.append(rid)
                amount = None
            else:
                amount = term.stoichiometry
                assert term.species == "O2" and term.kinetic_order == 0
                assert delta + 2 * amount == 0, rid
            counts[key, "surplus" if delta > 0 else "deficit", amount] += 1
            if key == "mcm-full":
                complete[pair] = delta, amount
            else:
                assert complete[pair] == (delta, amount), rid

    # A swap between two IDs could preserve all counts. Pin the full IDs
    # with no declaration in the MCM rows of the reviewed oxygen.jsonl.
    assert hashlib.sha256("\n".join(sorted(blocked)).encode()).hexdigest() == (
        "fb7c9c74c3378e1366fd5dea3ebdc1acfe799b6ccc59b86a8284b6aa48b5d992"
    )
    # Each count uses the listed atom balance and signed O2 per event.
    assert counts == {
        ("mcm-full", "deficit", 1): 2217,
        ("mcm-full", "surplus", -1): 1277,
        ("mcm-full", "surplus", -2): 111,
        ("mcm-full", "deficit", None): 48,
        ("mcm-full", "surplus", None): 121,
        ("mcm", "deficit", 1): 123,
        ("mcm", "surplus", -1): 64,
        ("mcm", "deficit", None): 2,
    }


def test_semantic_evidence(release, tmp_path, monkeypatch):
    """Ignore presentation, detect lost host inputs and reversed atom signs."""
    row = _case(release, tmp_path, "camx", "12")
    rid = row["id"]
    (attempt,) = row["attempts"]
    before = {rid: dict(row, outcome=row["conversion"])}
    (rate,) = [i for i in attempt["external"] if i["status"] == "required"]
    fields = ("quantity", "provider", "species", "units", "role", "channels")

    def pin(value):
        data = {rid: {"default": value}}
        text = json.dumps(data, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()

    monkeypatch.setattr(
        sweep, "REQUIRED_INPUTS", pin([{k: rate[k] for k in fields}])
    )
    monkeypatch.setattr(sweep, "ATOM_LEDGERS", pin({"O": -2.0}))
    monkeypatch.setattr(
        sweep, "BLOCKER_KEYS", pin(["atom_residual", "native_conversion"])
    )
    monkeypatch.setattr(sweep, "GAP_KEYS", pin([]))

    def check():
        path = tmp_path / "rows.jsonl"
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        sweep._verify_rows(path, before)

    rate["evidence"] = "different wording"
    attempt["blockers"]["atom_residual"] = "different guidance"
    attempt["external"].reverse()
    check()
    rate["status"] = "conditional"
    with pytest.raises(ValueError, match="required external inputs"):
        check()
    rate["status"] = "required"
    attempt["source_atom_delta"]["O"] = 2.0
    with pytest.raises(ValueError, match="source atom ledgers"):
        check()
    attempt["source_atom_delta"]["O"] = -2.0
    guidance = attempt["blockers"].pop("atom_residual")
    with pytest.raises(ValueError, match="blocker keys"):
        check()
    attempt["blockers"]["atom_residual"] = guidance
    attempt["gaps"]["light"] = "spurious"
    with pytest.raises(ValueError, match="review flags"):
        check()


@pytest.mark.parametrize(
    ("key", "label", "primary", "scale", "line"),
    [
        ("camx", "156", "1", 0.07, 14),
        ("pmcamx", "97", "65", 0.0, 11),
    ],
)
def test_secondary_light(release, tmp_path, key, label, primary, scale, line):
    """Review a source relation without turning it into a new forcing."""
    snapshot = release[1][key]
    row = _case(release, tmp_path, key, label)
    (attempt,) = row["attempts"]
    assert attempt["binding"] == "rejected"
    assert attempt["integration"] == "not attempted"
    assert attempt["dependencies"]["deck_photolysis"].startswith("unknown")
    deck = attempt["deck_photolysis"]
    assert deck["role"] == "secondary"
    assert deck["primary_id"] == snapshot["id"] + "/" + primary
    assert deck["scale"] == scale and deck["link_line"] == line
    assert ("zero deck scale" in row["action"]) == (scale == 0)
    source = snapshot["files"][0]
    assert (deck["file"], deck["sha256"]) == (source["name"], source["sha256"])
    parent = _case(release, tmp_path, key, primary)
    evidence = parent["attempts"][0]["deck_photolysis"]
    assert evidence["role"] == "primary"
    assert evidence["primary_id"] == parent["id"]
    assert evidence["primary_line"] == (10 if key == "camx" else 8)
    assert "scale" not in evidence
    altered = dict(snapshot, files=[dict(source, sha256="0" * 64)])
    with pytest.raises(ValueError, match="deck provenance"):
        sweep._deck_evidence(key, altered, row)


@pytest.mark.parametrize(
    ("key", "label", "fault"),
    [
        ("mcm-full", "1000", "RO2 pool: requires external input"),
        ("camx", "12", "listed products minus reactants (atoms)"),
        ("camx", "12", "effective rate law: requires external input"),
        ("mcm-full", "1000", "field"),
    ],
)
def test_incomplete_denial(release, tmp_path, monkeypatch, key, label, fault):
    """The rejection must retain every actionable line and its field."""
    bind = sweep.bind_closed_box

    def corrupt(**kwargs):
        with pytest.raises(sweep.IncompatibleBoxInputError) as caught:
            bind(**kwargs)
        error = caught.value
        reason = str(error).removeprefix("selection: ")
        if fault == "field":
            error.field = "inputs"
            raise error
        assert fault in reason
        lines = [line for line in reason.splitlines() if fault not in line]
        raise sweep.IncompatibleBoxInputError(error.field, "\n".join(lines))

    monkeypatch.setattr(sweep, "bind_closed_box", corrupt)
    with pytest.raises(ValueError, match="incorrect selection denial"):
        _case(release, tmp_path, key, label)


@pytest.mark.parametrize(
    "field", ["replacement", "target_change", "other_processes"]
)
@pytest.mark.parametrize("unit", ["mol", "mol_m3"])
def test_spurious_exchange(release, tmp_path, monkeypatch, field, unit):
    """Corrupt only one scale while keeping the other at zero."""
    original = GasChemistry.report

    def corrupt(self, state, **kwargs):
        report = original(self, state, **kwargs)
        report["species"]["O"][field][unit] = 1e-8
        return report

    monkeypatch.setattr(GasChemistry, "report", corrupt)
    with pytest.raises(ValueError, match="unexpected species exchange"):
        _case(release, tmp_path, "waccm", "OH_OH")


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("drop", "missing channel"),
        ("wrong sign", "expected"),
        ("wrong device", "invalid CPU"),
        ("underflow", "underflowed"),
        ("nonfinite", "nonfinite"),
        ("no accepted trial", "invalid CPU"),
        ("inert", "inert gas"),
        ("external", "unclosed"),
    ],
)
def test_false_success(release, tmp_path, monkeypatch, fault, reason):
    """Even a normally returning step and budget cannot excuse bad evidence."""
    original = GasChemistry.report

    def corrupt(self, state, **kwargs):
        report = original(self, state, **kwargs)
        (channel,) = report["channels"].values()
        if fault == "drop":
            report["channels"].clear()
        elif fault == "wrong sign":
            report["species"]["O"]["chemistry"]["mol_m3"] *= -1
        elif fault == "wrong device":
            report["backend"] = "unavailable"
        elif fault == "underflow":
            channel["extent_mol_m3"] = 5e-324
        elif fault == "nonfinite":
            channel["extent_mol_m3"] = float("nan")
        elif fault == "no accepted trial":
            report["statistics"]["accepted"] = 0
        elif fault == "inert":
            state.gas.concentration[0, 0] = report["final_kg_m3"][0] = 0
        elif fault == "external":
            report["mass_kg"]["per_box"]["external"] = 1e-20
        return report

    monkeypatch.setattr(GasChemistry, "report", corrupt)
    with pytest.raises(ValueError, match=reason):
        _case(release, tmp_path, "waccm", "OH_OH")


@pytest.mark.parametrize(
    ("scale", "reason"), [(0, "nonpositive"), (1e-6, "expected")]
)
def test_corrupt_flux(release, tmp_path, monkeypatch, scale, reason):
    """Suppress the actual channel or mix up cubic metres and cm³."""
    original = MolarKinetics.extent_rates
    monkeypatch.setattr(
        MolarKinetics,
        "extent_rates",
        lambda self, state: scale * original(self, state),
    )
    with pytest.raises(ValueError, match=reason) as failure:
        _case(release, tmp_path, "waccm", "OH_OH")
    assert "max_trials=2000" in failure.value.__notes__[0]


def test_denial_must_be_real(release, tmp_path, monkeypatch):
    """An unrelated failure or silent return is not an actionable denial."""
    monkeypatch.setattr(sweep, "bind_closed_box", lambda **kwargs: None)
    with pytest.raises(ValueError, match="unexpected successful binding"):
        _case(release, tmp_path, "mcm-full", "1000")


def test_inventory_drift(tmp_path):
    """A retained count cannot hide a dropped or reclassified ID."""
    row = dict(
        outcome="rejected",
        first_diagnostic="reason",
        revision="a",
        source_id="b",
    )
    original = {"one": row}
    with pytest.raises(ValueError, match="added.*two.*removed.*one"):
        sweep._compare(original, {"two": row})
    with pytest.raises(ValueError, match="first_diagnostic.*one"):
        sweep._compare(original, {"one": dict(row, first_diagnostic="changed")})
    baseline = tmp_path / "baseline"
    baseline.write_bytes(b"")
    with pytest.raises(ValueError, match="original"):
        sweep.assess(tmp_path / "report", baseline)
    assert not (tmp_path / "report").exists()
    with pytest.raises(ValueError, match="missing results.*one"):
        sweep._verify_rows(baseline, original)


def test_trial_exhaustion(release, tmp_path, monkeypatch):
    """Preserve the solver error and the failing case, without a retry."""

    def limited(**options):
        return ChemistrySolver(**(options | {"max_trials": 1}))

    monkeypatch.setattr(sweep.checks, "ChemistrySolver", limited)
    with pytest.raises(
        RuntimeError,
        match="maximum trial count exceeded without accepting a step",
    ) as error:
        _case(release, tmp_path, "waccm", "OH_OH")
    assert "max_trials=1" in error.value.__notes__[0]
