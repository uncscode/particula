"""Cross-check grouped pair counts, order controls and planted faults."""

from collections import Counter
from copy import deepcopy
from itertools import combinations, permutations, product
from math import ulp

import pytest
from particula.dynamics.chemistry.catalog import (
    ChemistryCatalog,
    requirements,
    store,
)
from particula.dynamics.chemistry.catalog.closed_box import bind_closed_box
from particula.dynamics.chemistry.process import GasChemistry
from scripts import assess_catalog_networks as study
from scripts import audit_chemistry_catalog as audit
from scripts import catalog_network_checks as checks
from scripts import catalog_pair_screen as pairs


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    """Read the same offline bytes as the full assessment."""
    work = tmp_path_factory.mktemp("network")
    catalog = ChemistryCatalog(work / "catalog")
    sources = audit._install(catalog, work / "assets")
    return catalog, {key: s["id"] for key, s in sources.items()}


def _rows(catalog, ids):
    rows = {}
    for rid in ids:
        report = catalog.requirements([rid], close_oxygen=True)
        row = report["channels"][rid]
        sid = row["snapshot"]
        rows[rid] = dict(
            row,
            configuration=sid,
            mechanism=catalog.show(sid)["mechanism"],
            route="default" if row["native_reaction"] else "blocked",
            basis="fixture",
        )
    return rows


def _brute_force(catalog, rows):
    # No inverted keys. Ask the public boundary separately for each pair.
    counts: Counter = Counter()
    flags: Counter = Counter()
    degree: Counter = Counter()
    for a, b in combinations(rows, 2):
        report = catalog.requirements([a, b], close_oxygen=True)
        kinds = {
            c["kind"] for c in report["conflicts"] + report["source_conflicts"]
        }
        if "repeated" in kinds:
            kinds.discard("parallel")
        flags.update(kinds)
        if any(not r["native_reaction"] for r in report["channels"].values()):
            counts["ineligible"] += 1
        elif requirements.assembly_error(report, binding=True):
            counts["conflict"] += 1
        elif len(report["snapshots"]) > 1:
            counts["cross_snapshot"] += 1
        else:
            counts["candidate"] += 1
            degree.update((a, b))
    return counts, flags, degree


def _check_screen(catalog, ids):
    rows = _rows(catalog, ids)
    reference, warnings, degree = _brute_force(catalog, rows)
    for order in (ids, ids[::-1]):
        counts, flags, nodes, edges, strata, _ = pairs.screen(
            {rid: rows[rid] for rid in order}
        )
        assert counts == reference
        assert flags == warnings
        assert all(n["degree"] == degree[rid] for rid, n in nodes.items())
        assert set(degree) == {rid for edge in edges for rid in edge}
        assert sum(strata.values()) == reference["candidate"]
    return warnings


def test_release_pairs(release):
    """Include two oxygen policies, isolated routes, pools and SOAP bins."""
    catalog, s = release
    choices = {
        "waccm": checks.TRIO,
        "camx": ["1", "3"],
        "mcm": ["7", "114"],
        "mcm-full": ["1000", "2741"],
        "e3sm": ["HO2NO2f"],
        "pmcamx-soap": ["SOAP1", "SOAP2"],
        "pmcamx-soap-alt": ["SOAP1", "SOAP2"],
    }
    ids = [
        s[key] + "/" + label
        for key, labels in choices.items()
        for label in labels
    ]
    warnings = _check_screen(catalog, ids)
    assert warnings["SOAP"] == 4 and warnings["RO2"] >= 1
    assert warnings["overlap"] >= 3


def test_local_pairs(tmp_path):
    """Same spelling, same formula and same law are distinct questions."""
    catalog = ChemistryCatalog(tmp_path / "db")
    path = tmp_path / "source"
    path.write_text(
        "#SETVAR\nO2;\n#EQUATIONS\n<1> O = O1D : 1;\n<2> O = O1D : 1.0;\n"
        "<3> O = O1D : 2;\n<4> HO + O = H + O2 : 1e-12;\n<5> OH + O1D = H + O2 : 2e-12;\n"
    )
    first = catalog.import_file("mcm", path, release="1", mechanism="test")
    path.write_text("#EQUATIONS\n<1> O = O1D : 3;\n")
    second = catalog.import_file("mcm", path, release="2", mechanism="test")
    ids = [first + "/" + str(i) for i in range(1, 6)] + [second + "/1"]
    warnings = _check_screen(catalog, ids)
    assert warnings == Counter(
        repeated=1, parallel=2, alias=1, overlap=3, revision=1
    )


@pytest.mark.parametrize(
    "extra,reason",
    [
        (("camx", "1"), "photolysis"),
        (("e3sm", "HO2NO2f"), "falloff"),
        (("mcm-full", "1000"), "signed transfers"),
        (("pmcamx-soap", "SOAP1"), "yield_basis"),
        (("camx", "3"), "overlap"),
    ],
)
def test_rejected_extensions(release, tmp_path, extra, reason):
    """Adding a third channel cannot hide existing source restrictions."""
    catalog, s = release
    ids = [s["waccm"] + "/" + label for label in checks.TRIO[:2]]
    checks.selection(catalog, ids, False)
    ids.append(s[extra[0]] + "/" + extra[1])
    errors = set()
    for order in permutations(ids):
        path = tmp_path / "lock"
        catalog.export(order, path, target="lock", close_oxygen=True)
        with pytest.raises(ValueError) as error:
            bind_closed_box(lock_path=path, inputs={})
        errors.add(str(error.value))
    assert len(errors) == 1
    assert reason.lower() in errors.pop().lower()


def test_trio(release, tmp_path):
    """Exhaust the three-channel selection and gas-layout cross product."""
    catalog, s = release
    rows = {
        s["waccm"] + "/" + label: dict(configuration="waccm", label=label)
        for label in checks.TRIO
    }
    groups = list(study._trio(rows))
    runs = [
        result
        for case in groups
        for result in study._run(catalog, case, tmp_path / "lock")
    ]
    assert len(groups) == 7 and len(runs) == 30
    assert len({r["lock"] for r in runs}) == 7
    assert len({r["order"] for r in runs}) == 15


def test_step_and_faults(release, tmp_path):
    """Reject competing targets, flipped flux, missing pathways and drift."""
    catalog, s = release
    ids = [s["waccm"] + "/" + label for label in checks.TRIO]
    lock = checks.selection(catalog, ids, False)
    path = tmp_path / "lock"
    result = checks.exercise(lock, path, "step", True)
    target = next(iter(result["controls"]["forcing"]["targets"]))
    box = bind_closed_box(lock_path=path, inputs=result["inputs"])
    with pytest.raises(ValueError, match="duplicate reservoir"):
        GasChemistry(box.bound, prescribed=[target], **result["controls"])
    sample = result["samples"][0]
    assert sample["observed"]["target"][target] > 0
    assert sample["observed"]["replacement"][target] != 0
    for key, name in [
        ("extent", ids[0]),
        ("replacement", target),
        ("final", "NO2"),
    ]:
        corrupt = deepcopy(sample["observed"])
        corrupt[key][name] *= -1 if key == "replacement" else 0
        with pytest.raises(ValueError, match=key):
            checks._component_error(sample["expected"], corrupt)
    bad = deepcopy(sample["report"])
    bad["channels"][ids[0]]["orders"] = {"gas:OH": 2}
    _, refs = checks._inputs(lock["reactions"])
    with pytest.raises(ValueError, match="kinetic orders"):
        checks._check_channels(bad, refs, {"extent": {}})
    for key in ("mass", "O"):
        bad = deepcopy(result)
        bad["samples"][0]["budgets"][key] = 1e-6
        with pytest.raises(ValueError, match="balance"):
            checks.compare(result, bad)


def test_array():
    """Verify feasible level pairs independently, including constrained rows."""
    profiles = [
        ("one", "law", "cycle", False),
        ("two", "other", "chain", True),
        ("one", "other", "chain", False),
    ]
    selected, n = study.covering_array(profiles)
    assert selected == study.covering_array(profiles[::-1])[0]
    expected = [(*p, m) for p, m in product(profiles, study.MODES)]
    total = 0
    for i, j in combinations(range(5), 2):
        target = {(r[i], r[j]) for r in expected}
        assert {(r[i], r[j]) for r in selected} == target
        total += len(target)
    assert n == total


@pytest.mark.parametrize("label", ["1448", "1938", "5510"])
def test_connected_alternatives(release, tmp_path, label):
    """Advance each supplemental shared-NO pair outside the frozen screen."""
    catalog, sources = release
    ids = [sources["mcm-full"] + "/" + n for n in ("10", label)]
    lock = checks.selection(catalog, ids, False)
    path = tmp_path / "connected.lock"
    catalog.export(ids, path, target="lock")
    inputs, _ = checks._inputs(lock["reactions"])
    box = bind_closed_box(lock_path=path, inputs=inputs)
    assert box.to_dict()["species_map"]["gas:NO"]["channels"] == sorted(ids)
    result = checks.exercise(lock, path, "closed", False)
    assert set(result["samples"][-1]["observed"]["extent"]) == set(ids)


def test_shifted_subsets(release, tmp_path):
    """Move every gas column, including the middle of odd-width layouts."""
    catalog, sources = release
    ids = [sources["waccm"] + "/" + label for label in checks.TRIO]
    path = tmp_path / "shift.lock"
    for size in (1, 2, 3):
        for subset in combinations(ids, size):
            lock = checks.selection(catalog, subset, False)
            canonical = checks.exercise(lock, path, "closed", False)
            shifted = checks.exercise(lock, path, "closed", False, shift=True)
            cols = canonical["inputs"]["columns"]
            assert shifted["inputs"]["columns"] == cols[1:] + cols[:1]
            checks.compare(canonical, shifted)


def _mutated_report(monkeypatch, mutate, *, reseal=True):
    """Refresh the digest unless the test targets the digest itself."""
    original = GasChemistry.report

    def corrupted(self, aerosol, *, box=0):
        report = original(self, aerosol, box=box)
        mutate(report, aerosol)
        if reseal:
            del report["sha256"]
            report["sha256"] = store._fingerprint(report)
        return report

    monkeypatch.setattr(GasChemistry, "report", corrupted)


def _mutated_step(release, tmp_path, monkeypatch, mutate):
    catalog, sources = release
    ids = [sources["waccm"] + "/" + label for label in checks.TRIO]
    lock = checks.selection(catalog, ids, False)
    _mutated_report(monkeypatch, lambda report, _: mutate(report["species"]))
    checks.exercise(lock, tmp_path / "lock", "step", True)


def test_reversed_chemistry(release, tmp_path, monkeypatch):
    """Consistent units and correct extents cannot excuse a flipped sign."""

    def reverse(rows):
        chemistry = rows["NO2"]["chemistry"]
        assert chemistry["mol_m3"] > 0
        for unit in chemistry:
            chemistry[unit] *= -1

    with pytest.raises(ValueError, match="NO2 chemistry"):
        _mutated_step(release, tmp_path, monkeypatch, reverse)


@pytest.mark.parametrize(
    "field",
    [
        "initial",
        "final",
        "chemistry",
        "replacement",
        "target_change",
        "other_processes",
    ],
)
@pytest.mark.parametrize("unit", ["mol_m3", "mol", "kg_m3", "kg"])
def test_ledger_units(release, tmp_path, monkeypatch, field, unit):
    """Every unit must agree, including the four undeclared exchange lanes."""

    def corrupt(rows):
        name = "NO2" if field == "other_processes" else "HO2"
        rows[name][field][unit] = 0.01

    with pytest.raises(ValueError, match=field):
        _mutated_step(release, tmp_path, monkeypatch, corrupt)


@pytest.mark.parametrize(
    "field,value",
    [
        ("role", "buffered reactant"),
        ("prescribed", False),
        ("mechanism_species", "gas:OH"),
    ],
)
def test_ledger_identity(release, tmp_path, monkeypatch, field, value):
    """The stepped HO₂ reservoir both feeds and receives material."""

    def corrupt(rows):
        assert rows["HO2"]["role"] == "shared reservoir"
        rows["HO2"][field] = value

    with pytest.raises(ValueError, match="HO2 identity"):
        _mutated_step(release, tmp_path, monkeypatch, corrupt)


def test_signed_cancellation():
    """Allow small cancellation error without hiding an isolated trace."""
    net = {"source": 1, "sink": -1}
    near = {"source": 1.0, "sink": 1.0 - 1e-14}
    checks._check_chemistry("X", 0.0, net, near, checks.BUDGET_RTOL)
    for extents in (
        {"source": 1e-25, "sink": 0.0},
        {"source": 1.0, "sink": 0.999},
    ):
        with pytest.raises(ValueError, match="X chemistry"):
            checks._check_chemistry("X", 0.0, net, extents, checks.BUDGET_RTOL)


def test_undeclared_trace(release, tmp_path, monkeypatch):
    """Even a unit-consistent trace cannot invent a second gas writer."""

    def corrupt(rows):
        row = rows["NO2"]
        row["other_processes"] = {
            unit: amount * 1e-20 for unit, amount in row["chemistry"].items()
        }

    with pytest.raises(ValueError, match="NO2 other_processes must be zero"):
        _mutated_step(release, tmp_path, monkeypatch, corrupt)


@pytest.fixture
def trio_lock(release):
    """Select the pinned WACCM trio for report mutations."""
    catalog, sources = release
    ids = [sources["waccm"] + "/" + label for label in checks.TRIO]
    return checks.selection(catalog, ids, False)


@pytest.mark.parametrize("mode", ["constant", "step"])
@pytest.mark.parametrize("at_end", [False, True])
def test_wrong_dose(trio_lock, tmp_path, monkeypatch, mode, at_end):
    """Check cumulative mol s/m³ at both knots, including an incorrect reset."""

    def corrupt(report, _):
        if (report["start_s"] > 0) == at_end:
            exposure = report["exposure_mol_s_m3"]
            exposure["HO2"] = exposure["HO2"] * 0.5 if at_end else -999.0

    _mutated_report(monkeypatch, corrupt)
    with pytest.raises(ValueError, match="exposure"):
        checks.exercise(trio_lock, tmp_path / "lock", mode, True)


@pytest.mark.parametrize("mode", ["closed", "constant", "step"])
def test_exposure_identity(trio_lock, tmp_path, monkeypatch, mode):
    """Reject missing, extra and relabeled reservoir doses."""

    def corrupt(report, _):
        exposure = report["exposure_mol_s_m3"]
        if mode == "constant":
            exposure.clear()
        else:
            exposure["NO2"] = exposure.pop("HO2", 0)

    _mutated_report(monkeypatch, corrupt)
    with pytest.raises(ValueError, match="exposure"):
        checks.exercise(trio_lock, tmp_path / "lock", mode, False)


@pytest.mark.parametrize(
    "key,value",
    [
        ("accepted", 0),
        ("accepted", 7),
        ("accepted", True),
        ("rejected", -1),
        ("rejected", 2000),
        ("domain_rejected", 2000),
        ("rate_calls", 0),
        ("jacobian_calls", 1),
        ("time_derivative_calls", 1),
        ("factorizations", 1),
        ("linear_solves", 1),
        ("linear_solves", False),
        ("max_trials", 3000),
        ("method", "ros3"),
        ("start_s", 0),
    ],
)
def test_interval_work(trio_lock, tmp_path, monkeypatch, key, value):
    """Require a complete second interval under the configured RK23 limits."""

    def corrupt(report, _):
        if report["start_s"] > 0:
            for group in (report["statistics"], report["solver"], report):
                if key in group:
                    group[key] = value
                    break

    _mutated_report(monkeypatch, corrupt)
    with pytest.raises(ValueError, match="trial counts|solver or interval"):
        checks.exercise(trio_lock, tmp_path / "lock", "step", True)


@pytest.mark.parametrize(
    "key,value,error",
    [
        ("format", "particula.gas-budget/2", "format"),
        ("sha256", "0" * 64, "fingerprint"),
        ("box", None, "format"),
        ("box_digest", "0" * 64, "fingerprint"),
    ],
)
def test_budget_archive(trio_lock, tmp_path, monkeypatch, key, value, error):
    """Check both fingerprints independently of the budget format."""

    def corrupt(report, _):
        if key == "box_digest":
            report["box"]["sha256"] = value
        else:
            report[key] = value

    _mutated_report(monkeypatch, corrupt, reseal=key != "sha256")
    with pytest.raises(ValueError, match=error):
        checks.exercise(trio_lock, tmp_path / "lock", "step", True)


@pytest.mark.parametrize("fault", ["missing", "extra", "retry", "calls"])
def test_rk23_work(trio_lock, tmp_path, monkeypatch, fault):
    """Rehashed counters must describe possible work in a single segment."""

    def corrupt(report, _):
        work = report["statistics"]
        if fault == "missing":
            del work["linear_solves"]
        elif fault == "extra":
            work["extra"] = 0
        elif fault == "retry":
            work.update(
                accepted=8, rejected=1, domain_rejected=0, rate_calls=36
            )
        else:
            work.update(
                accepted=9, rejected=1, domain_rejected=1, rate_calls=36
            )

    _mutated_report(monkeypatch, corrupt)
    with pytest.raises(ValueError, match="trial counts"):
        checks.exercise(trio_lock, tmp_path / "lock", "step", True)


@pytest.mark.parametrize(
    "fault", ["selection", "oxygen", "columns", "mapping", "forcing", "source"]
)
def test_detached_provenance(trio_lock, tmp_path, monkeypatch, fault):
    """Refresh both digests without changing the originally requested run."""

    def corrupt(report, _):
        box = report["box"]
        if fault == "selection":
            box["selection_sha256"] = "0" * 64
        elif fault == "oxygen":
            box["close_oxygen"] = True
        elif fault == "columns":
            box["inputs"]["columns"].reverse()
        elif fault == "mapping":
            box["species_map"].clear()
        elif fault == "forcing":
            report["forcing"]["targets"]["HO2"]["values"][0] *= 2
        else:
            first, second, _ = report["channels"].values()
            first["reaction_id"] = second["reaction_id"]
        del box["sha256"]
        box["sha256"] = store._fingerprint(box)

    _mutated_report(monkeypatch, corrupt)
    with pytest.raises(ValueError, match="provenance|source reaction identity"):
        checks.exercise(trio_lock, tmp_path / "lock", "step", True)


def test_initial_inert_density(trio_lock, tmp_path, monkeypatch):
    """An unchanged tracer can still start at the wrong kg/m³."""
    simulation = checks.simulation

    def double_tracer(*, inputs, **kwargs):
        data = deepcopy(inputs)
        next(c for c in data["columns"] if c["name"] == "N2")["initial"] *= 2
        return simulation(inputs=data, **kwargs)

    monkeypatch.setattr(checks, "simulation", double_tracer)
    with pytest.raises(ValueError, match="initial inert density"):
        checks.exercise(trio_lock, tmp_path / "lock", "closed", False)


def test_erased_consumption(release, tmp_path, monkeypatch):
    """Detect trace loss hidden by the relative final concentration bound."""
    catalog, sources = release
    ids = [sources["mcm"] + "/" + label for label in ("483", "7")]
    lock = checks.selection(catalog, ids, True)

    def erase(report, state):
        for name in ("NO", "O3"):
            row = report["species"][name]
            start = row["initial"]["mol_m3"]
            loss = -row["chemistry"]["mol_m3"]
            assert 10 * ulp(start) < loss < checks.COMPONENT_RTOL * start
            row["final"] = row["initial"].copy()
            i = list(state.gas.name).index(name)
            report["final_kg_m3"][i] = row["initial"]["kg_m3"]
            state.gas.concentration[0, i] = row["initial"]["kg_m3"]

    _mutated_report(monkeypatch, erase)
    with pytest.raises(ValueError, match="unbalanced species change"):
        checks.exercise(lock, tmp_path / "lock", "closed", True)


def test_sub_spacing_change():
    """An unrepresentable endpoint change still requires a signed ledger."""
    start = 1e-8
    trace = ulp(start) / 8
    row = {
        k: {"mol_m3": v}
        for k, v in dict(
            initial=start,
            final=start,
            chemistry=-trace,
            replacement=0,
            target_change=0,
        ).items()
    }
    checks._check_change("X", row, start, start)
    with pytest.raises(ValueError, match="chemistry"):
        checks._check_chemistry(
            "X", 0, {"loss": -1}, {"loss": trace}, checks.BUDGET_RTOL
        )


@pytest.mark.parametrize("budgets", [{}, {"N": 0, "O": 0}, {"N": float("nan")}])
def test_compare_bad_budgets(budgets):
    """Missing balances, extra elements and NaNs cannot establish parity."""
    first: dict = dict(
        lock="fixture",
        samples=[dict(expected={}, observed={}, budgets={"N": 0.0})],
    )
    second = deepcopy(first)
    second["samples"][0]["budgets"] = budgets
    for a, b in ((first, second), (second, first)):
        with pytest.raises(ValueError, match="balance"):
            checks.compare(a, b)


@pytest.mark.parametrize("fault", ["group", "species", "infinite", "nan"])
def test_compare_bad_observations(fault):
    """Reject asymmetric identities and matching nonfinite observations."""
    first: dict = dict(
        lock="fixture",
        samples=[dict(expected={}, observed={"final": {"NO": 0}}, budgets={})],
    )
    second = deepcopy(first)
    observed = second["samples"][0]["observed"]
    if fault == "group":
        observed["extra"] = {}
    elif fault == "species":
        observed["final"]["extra"] = 0
    else:
        value = float("inf") if fault == "infinite" else float("nan")
        for run in (first, second):
            run["samples"][0]["observed"]["final"]["NO"] = value
    for a, b in ((first, second), (second, first)):
        with pytest.raises(ValueError, match="changed"):
            checks.compare(a, b)
