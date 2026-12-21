"""Exercise isolated catalog routes and corrupt the native CPU evidence."""

import pytest
from particula.dynamics.chemistry.binding import MolarKinetics
from particula.dynamics.chemistry.catalog import ChemistryCatalog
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
