"""Isolated oxygen budgets for transport model rows outside MCM."""

import json
import math

import pytest
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.binding import BoundMechanism
from particula.dynamics.chemistry.catalog import ChemistryCatalog, reservoir
from particula.dynamics.chemistry.catalog.cli import main
from particula.dynamics.chemistry.catalog.closed_box import (
    MissingBoxInputError,
    bind_closed_box,
)
from particula.dynamics.chemistry.process import ChemistrySolver
from particula.dynamics.chemistry.tests.budget_cases import budget_report
from scripts import audit_chemistry_catalog as audit

# Transcribed from the pinned decks. Each entry gives reactants, products,
# A and C in A exp(C/T) as evaluated by the host, and signed O2 per event.
_CASES = {
    ("camx", "5"): ("NO2 O", "NO", 5.1e-12, 198, 1),
    ("camx", "15"): ("O HO2", "OH", 3.0e-11, 200, 1),
    ("camx", "26"): ("NO2 O3", "NO3", 1.4e-13, -2470, 1),
    ("camx", "30"): ("NO2 NO3", "NO2 NO", 4.5e-14, -1260, 1),
    ("camx", "31"): ("O NO3", "NO2", 1.7e-11, 0, 1),
    ("camx", "33"): ("NO3 HO2", "NO2 OH", 4.0e-12, 0, 1),
    ("camx", "34"): ("O3 NO3", "NO2", 1.0e-17, 0, 2),
    ("camx", "35"): ("NO3 NO3", "NO2 NO2", 8.5e-13, -2450, 1),
    ("pmcamx", "4"): ("NO2 O", "NO", 5.6e-12, 180, 1),
    ("pmcamx", "7"): ("NO2 O3", "NO3", 1.2e-13, -2450, 1),
    ("pmcamx", "17"): ("NO2 NO3", "NO2 NO", 4.5e-14, -1260, 1),
    ("pmcamx", "44"): ("O HO2", "OH", 3.0e-11, 200, 1),
    ("pmcamx", "46"): ("O NO3", "NO2", 1.0e-11, 0, 1),
    ("pmcamx", "48"): ("NO3 HO2", "HNO3", 3.5e-12, 0, 1),
    ("pmcamx", "49"): ("O3 NO3", "NO2", 1.0e-17, 0, 2),
    ("pmcamx", "50"): ("NO3 NO3", "NO2 NO2", 8.5e-13, -2450, 1),
    ("cmaq", "R037"): ("O3 NO2", "NO3", 1.2e-13, -2450, 1),
    ("cmaq", "R054"): ("NO2 O", "NO", 5.3e-12, 200, 1),
    ("cmaq", "R061"): ("NO3 NO2", "NO NO2", 4.35e-14, -1335, 1),
    ("cmaq", "R062"): ("NO3 NO3", "NO2 NO2", 8.5e-13, -2450, 1),
    ("cmaq", "R148"): ("CH2O NO3", "HO2 CO HNO3", 2.0e-12, -2440, -1),
    ("e3sm", "lch3o2"): (
        "CH3O2 CH3O2",
        "CH2O CH2O HO2 HO2",
        9.5e-14,
        390,
        -1,
    ),
    ("e3sm", "lch3o2_no"): ("CH3O2 NO", "CH2O HO2 NO2", 2.8e-12, 300, -1),
    ("waccm", "CH2O_NO3"): ("CH2O NO3", "CO HO2 HNO3", 6e-13, -2058, -1),
    ("waccm", "CH2O_O"): ("CH2O O", "HO2 OH CO", 3.4e-11, -1600, -1),
    ("waccm", "CH3O2_CH3O2a"): (
        "CH3O2 CH3O2",
        "CH2O CH2O HO2 HO2",
        5e-13,
        -424,
        -1,
    ),
    ("waccm", "CH3O2_NO"): ("CH3O2 NO", "CH2O NO2 HO2", 2.8e-12, 300, -1),
    ("waccm", "O1D_CH4a"): ("O1D CH4", "CH3O2 OH", 1.31e-10, 0, -1),
    ("waccm", "O1D_CH4b"): ("O1D CH4", "CH2O H HO2", 3.5e-11, 0, -1),
    ("wrf-chem", "T005"): ("O1D H2", "HO2 OH", 1.1e-10, 0, -1),
    ("wrf-chem", "T022"): ("NO3 HO2", "OH NO2", 2.3e-12, 170, 1),
    ("wrf-chem", "T041"): ("CH2O NO3", "CO HO2 HNO3", 6e-13, -2058, -1),
}
# Atoms in C, H, N, O order.
_ATOMS = {
    "CH2O": (1, 2, 0, 1),
    "CH3O2": (1, 3, 0, 2),
    "CH4": (1, 4, 0, 0),
    "CO": (1, 0, 0, 1),
    "H": (0, 1, 0, 0),
    "H2": (0, 2, 0, 0),
    "HNO3": (0, 1, 1, 3),
    "HO2": (0, 1, 0, 2),
    "NO": (0, 0, 1, 1),
    "NO2": (0, 0, 1, 2),
    "NO3": (0, 0, 1, 3),
    "O": (0, 0, 0, 1),
    "O1D": (0, 0, 0, 1),
    "O2": (0, 0, 0, 2),
    "O3": (0, 0, 0, 3),
    "OH": (0, 1, 0, 1),
}
_IDS = ["-".join(case) for case in _CASES]


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    """Install the offline release with separate source snapshots."""
    work = tmp_path_factory.mktemp("hosts")
    catalog = ChemistryCatalog(work / "db")
    return catalog, audit._install(catalog, work / "assets")


def _rid(release, case):
    key, label = case
    return f"{release[1][key]['id']}/{label}"


def _net(case):
    lhs, rhs, _, _, oxygen = _CASES[case]
    left, right = lhs.split(), rhs.split()
    net = {n: right.count(n) - left.count(n) for n in {*left, *right}}
    return left, net | {"O2": oxygen}


def _box(case, temperature=275):
    """Give each reactant 10 nmol/m³ and finish at k c t = 0.25."""
    left, net = _net(case)
    _, _, a, c, _ = _CASES[case]
    rate = a * math.exp(c / temperature) * 6.02214076e17
    dose = 1e-8
    inputs = dict(
        format="particula.closed-gas-inputs/1",
        provenance="Synthetic equal doses",
        temperature_K=temperature,
        pressure_Pa=95000,
        duration_s=0.25 / (rate * dose),
        units="mol/m^3",
        columns=[
            dict(
                name=name,
                initial=4e-8 if name == "O2" else dose * (name in left),
                molar_mass_kg_per_mol=sum(
                    n * m
                    for n, m in zip(
                        _ATOMS[name],
                        (12.011, 1.008, 14.007, 15.999),
                        strict=True,
                    )
                )
                / 1000,
                saturation_ratio=0,
            )
            for name in sorted(net)
        ],
    )
    if net["O2"] < 0:
        inputs["accept_excess_oxygen"] = True
    if len(set(left)) == 1:
        extent = dose / 2 * (1 - 1 / 1.5)  # dc/dt = -2 k c^2
    elif any(net[name] == 0 for name in left):
        extent = dose * -math.expm1(-0.25)  # NO2 returns intact.
    else:
        extent = dose * (1 - 1 / 1.25)
    return inputs, extent


def test_inventory(release, tmp_path):
    """Pin every ID, its transcribed atom budget and its default refusals."""
    catalog, _ = release
    assert set(reservoir._host_pins()) == {_rid(release, c) for c in _CASES}
    for case in _CASES:
        rid = _rid(release, case)
        _, net = _net(case)
        for element in range(4):
            assert not sum(_ATOMS[n][element] * v for n, v in net.items())
        row = catalog.show(rid)
        term = row["reservoir_option"]["declaration"]
        assert (term["species"], term["stoichiometry"]) == ("O2", net["O2"])
        assert term["kinetic_order"] == 0 and term["evidence"]
        assert row["native_reaction"] is None
        for close in (False, True):
            with pytest.raises(ValueError, match="external material budget"):
                catalog.export([rid], tmp_path / "no.json", close_oxygen=close)


@pytest.mark.parametrize("case", _CASES, ids=_IDS)
def test_extent(release, tmp_path, case):
    """Match the analytic extent while evolving, holding or replacing O2."""
    catalog, _ = release
    rid = _rid(release, case)
    lock = tmp_path / "host.lock"
    catalog.export([rid], lock, target="lock", reservoir="O2")
    inputs, extent = _box(case)
    left, net = _net(case)
    duration = inputs["duration_s"]
    history = dict(
        format="particula.gas-targets/1",
        units="mol/m^3",
        times_s=[0, duration],
        targets={
            "O2": dict(
                source="model",
                provenance="Synthetic",
                values=[4e-8, 3e-8],
                qc=[0, 0],
                interpolation="linear",
                max_gap_s=duration,
            )
        },
    )
    for controls in ({}, {"prescribed": ["O2"]}, {"forcing": history}):
        run = budget_report(
            lock_path=lock,
            inputs=inputs,
            volume_m3=0.25,
            solver=ChemistrySolver(
                max_step=max(1, duration), rtol=1e-10, atol=1e-22
            ),
            **controls,
        )
        channel = run["channels"][rid]
        assert channel["orders"] == {
            **{"gas:" + n: left.count(n) for n in left},
            **({"gas:O2": 0} if net["O2"] < 0 else {}),
        }
        assert channel["extent_mol_m3"] == pytest.approx(
            extent, rel=2e-9, abs=0
        )
        for name, change in net.items():
            gas = run["species"][name]
            assert gas["chemistry"]["mol"] == pytest.approx(
                0.25 * change * extent, rel=2e-9, abs=1e-24
            )
            held = bool(controls) and name == "O2"
            assert gas["replacement"]["mol"] == pytest.approx(
                -0.25 * change * extent if held else 0, rel=2e-9, abs=1e-24
            )
        for table in (run["mass_kg"], *run["atoms_mol"].values()):
            totals = table["per_box"]
            assert abs(totals["residual"]) < 1e-12 * totals["initial"]


@pytest.mark.parametrize("case", _CASES, ids=_IDS)
def test_native_export(release, tmp_path, case):
    """Only O2 production survives without the study's excess O2 lock."""
    catalog, _ = release
    rid = _rid(release, case)
    native, lock = tmp_path / "native.json", tmp_path / "host.lock"
    catalog.export([rid], lock, target="lock", reservoir="O2")
    inputs, _ = _box(case)
    if _CASES[case][-1] > 0:
        catalog.export([rid], native, reservoir="O2")
        box = bind_closed_box(lock_path=lock, inputs=inputs)
        assert ReactionMechanism.load(native) == box.bound.mechanism
        assert not box.bound.requires_excess_oxygen
        return
    with pytest.raises(ValueError, match="bind_closed_box"):
        catalog.export([rid], native, reservoir="O2")
    assert not native.exists()
    box = bind_closed_box(lock_path=lock, inputs=inputs)
    assert box.bound.requires_excess_oxygen
    # A saved mechanism keeps the source ID, so it cannot shed the lock.
    box.bound.mechanism.save(native)
    detached = ReactionMechanism.load(native)
    with pytest.raises(ValueError, match="bind_closed_box"):
        BoundMechanism.from_gas(detached, box.gas, None)
    del inputs["accept_excess_oxygen"]
    with pytest.raises(MissingBoxInputError, match="accept_excess"):
        bind_closed_box(lock_path=lock, inputs=inputs)


@pytest.mark.parametrize(
    ("case", "caveat"),
    [
        (("camx", "30"), "not firmly established"),
        (("cmaq", "R061"), "not firmly established"),
        (("pmcamx", "17"), "not firmly established"),
        (("camx", "34"), "inferred, not measured"),
        (("pmcamx", "49"), "inferred, not measured"),
        (("camx", "33"), "no branching ratio"),
        (("wrf-chem", "T022"), "no branching ratio"),
        (("pmcamx", "48"), "almost entirely OH + NO2 + O2"),
        (("e3sm", "lch3o2"), "0.37 share"),
        (("waccm", "CH2O_O"), "30% H + HCO2"),
        (("waccm", "CH3O2_CH3O2a"), "Radical branch only"),
        (("waccm", "CH3O2_NO"), "ppm NO"),
        (("waccm", "O1D_CH4a"), "pressure squared"),
        (("wrf-chem", "T005"), "pressure squared"),
    ],
)
def test_caveats_travel_with_the_lock(release, case, caveat):
    """Show a source limit on selection, not just in the study text."""
    catalog, _ = release
    lock = catalog.selection([_rid(release, case)], reservoir="O2")
    assert caveat in lock["reservoir"]["applicability"]


def test_cli_export_reports_the_limit(release, tmp_path, monkeypatch, capsys):
    """A native file has no caveat field, so report it when writing one."""
    catalog, _ = release
    monkeypatch.setenv("PARTICULA_CHEM_CATALOG", str(catalog.path))
    lock, native = str(tmp_path / "o3.lock"), str(tmp_path / "o3.json")
    export = ["chem", "export", "--json", "--output"]

    def run(*args):
        main([*export, *args])
        return json.loads(capsys.readouterr().out)

    inferred = _rid(release, ("camx", "34"))
    select = [inferred, "--reservoir", "O2"]
    for result in (
        run(native, *select),
        run(lock, *select, "--target", "lock"),
        run(native, "--lock", lock),
    ):
        assert "inferred, not measured" in result["applicability"]
    plain = run(native, _rid(release, ("camx", "5")), "--reservoir", "O2")
    assert plain == {"output": native, "target": "native"}


def test_uci5_stays_blocked(release, tmp_path):
    """Its rate needs water vapor even though the O2 product is known."""
    catalog, snapshots = release
    rid = snapshots["e3sm"]["id"] + "/uci5"
    assert rid not in reservoir._host_pins()
    assert "reservoir_option" not in catalog.show(rid)
    assert (
        "host_adjustment"
        in catalog.requirements([rid])["channels"][rid]["blockers"]
    )
    for target in ("lock", "native"):
        with pytest.raises(ValueError, match="no reviewed reservoir"):
            catalog.export(
                [rid], tmp_path / "uci5", target=target, reservoir="O2"
            )


def test_competing_products_stay_isolated(release):
    """Never add both assignments of the same NO3 + HO2 loss."""
    catalog, _ = release
    pair = [_rid(release, c) for c in (("camx", "33"), ("pmcamx", "48"))]
    with pytest.raises(ValueError, match="isolated"):
        catalog.selection(pair, reservoir="O2")


def test_resource(monkeypatch, tmp_path):
    """A damaged registry must not authorize an ID."""
    (tmp_path / "host_oxygen.tsv").write_text("e3sm\tuci5\tHO2-O\tbogus\n")
    monkeypatch.setattr(reservoir, "files", lambda _: tmp_path)
    with pytest.raises(ValueError, match="inventory"):
        reservoir._host_pins.__wrapped__()
