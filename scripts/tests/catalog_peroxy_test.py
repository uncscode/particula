"""Offline MCM peroxy and oxygen product sources, isolated oxygen selection and CPU extent."""

import json
import math
import re
from collections import Counter

import pytest
from particula.dynamics.chemistry.catalog import (
    ChemistryCatalog,
    reservoir,
    store,
)
from particula.dynamics.chemistry.catalog.closed_box import (
    _WEIGHTS,
    IncompatibleBoxInputError,
    MissingBoxInputError,
    bind_closed_box,
)
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.dynamics.chemistry.tests.budget_cases import budget_report
from scripts.tests._catalog_sweep import run_sweep


@pytest.fixture(scope="module")
def release(offline_catalog):
    """Use a private copy of the verified offline release."""
    return offline_catalog()


def _molecular_rate(row, temperature):
    """Read the three source constants and literal KPP laws independently."""
    constants = {
        "KAPHO2": "5.2E-13*EXP(980./TEMP)",
        "KRO2HO2": "2.91E-13*EXP(1300./TEMP)",
        "KRO2NO3": "2.3E-12",
    }
    name, *terms = row["expression"].split("*")
    definitions = row["metadata"].get("rate_definitions", {})
    if name in constants:
        assert definitions == {name: constants[name]}
        terms = constants[name].split("*") + terms
    else:
        assert not definitions
        terms.insert(0, name)
    value = float(terms.pop(0))
    if terms and terms[0].startswith("EXP"):
        match = re.fullmatch(r"EXP\((\d+)\./TEMP\)", terms.pop(0))
        assert match
        value *= math.exp(int(match[1]) / temperature)
    assert len(terms) <= 1
    return value * (float(terms[0]) if terms else 1)


def test_peroxy_inventory(release):
    """Reconcile all pins with installed evidence, including branch identity."""
    catalog, snapshots = release
    pins = reservoir._peroxy_pins().copy()
    counts = Counter()
    for key in ("mcm", "mcm-full"):
        snapshot = snapshots[key]["id"]
        lock = catalog.selection([snapshot])
        manifest = lock["snapshots"][snapshot]
        for row in lock["reactions"]:
            rid = row["id"]
            term = reservoir.reviewed_term(row, manifest)
            if rid not in pins:
                assert (term is not None) == (
                    row["label"] == "14"
                    or rid in reservoir._product_pins()
                    or rid in reservoir._uptake_pins()
                )
                continue
            pins.pop(rid)
            assert term is not None
            assert (term.species, term.stoichiometry, term.kinetic_order) == (
                "O2",
                1,
                0,
            )
            lhs, rhs = row["reactants"], row["products"]
            assert all(n == 1 for n in (*lhs.values(), *rhs.values()))
            (radical,) = lhs.keys() - {"HO2", "NO3"}
            assert radical in manifest["RO2"]
            if "NO3" in lhs:
                branch = "R4"
                assert "NO2" in rhs and len(rhs) == 2
            else:
                assert "HO2" in lhs
                branch = "R6d" if "OH" in rhs else "R6a"
                assert len(rhs) == (2 if branch == "R6d" else 1)
            assert f" {branch} " in term.evidence[1]
            counts[key, branch] += 1
            a, c, b, ref = row["kinetics"]
            assert row["rate_model"] == dict(
                A=a,
                C=c,
                b=0,
                Tref=300,
                order=2,
                time_unit="s",
                temperature_unit="K",
                concentration_unit="molecule/cm^3",
                formula="A * (T/Tref)**b * exp(C/T)",
            )
            for temperature in (265, 310):
                assert a * (temperature / ref) ** b * math.exp(
                    c / temperature
                ) == pytest.approx(
                    _molecular_rate(row, temperature), rel=1e-15, abs=0
                )
    assert not pins
    assert counts == {
        ("mcm", "R4"): 50,
        ("mcm", "R6a"): 67,
        ("mcm", "R6d"): 2,
        ("mcm-full", "R4"): 947,
        ("mcm-full", "R6a"): 1192,
        ("mcm-full", "R6d"): 20,
    }


def _inputs(row):
    elements = row["metadata"]["elements"] | {"O2": {"O": 2}}
    return dict(
        format="particula.closed-gas-inputs/1",
        provenance="Synthetic, equal reactants",
        temperature_K=285,
        pressure_Pa=95000,
        duration_s=1,
        units="mol/m^3",
        columns=[
            dict(
                name=name,
                initial=1e-8 if name in row["reactants"] else 0,
                molar_mass_kg_per_mol=sum(
                    _WEIGHTS[a] * n for a, n in atoms.items()
                )
                / 1000,
                saturation_ratio=0,
            )
            for name, atoms in elements.items()
        ],
    )


def _extent(catalog, rid, path, molecular_rate, volume, prescribed):
    catalog.export([rid], path, target="lock", reservoir="O2")
    saved = json.loads(path.read_text())
    (row,) = saved["reactions"]
    report = budget_report(
        lock_path=path,
        inputs=_inputs(row),
        volume_m3=volume,
        solver=ChemistrySolver(rtol=1e-10, atol=1e-22),
        prescribed=["O2"] if prescribed else [],
    )
    k = molecular_rate * 6.02214076e17
    extent = 1e-8 * (k * 1e-8) / (1 + k * 1e-8)
    channel = report["channels"][rid]
    assert channel["orders"] == {"gas:" + n: 1 for n in row["reactants"]}
    assert channel["extent_mol_m3"] == pytest.approx(extent, rel=2e-8, abs=0)
    for name, item in report["species"].items():
        sign = -1 if name in row["reactants"] else 1
        assert item["chemistry"]["mol"] == pytest.approx(
            sign * extent * volume, rel=2e-8, abs=0
        )
    oxygen = report["species"]["O2"]
    assert oxygen["replacement"]["mol"] == pytest.approx(
        -extent * volume if prescribed else 0, rel=2e-8, abs=0
    )
    for table in (report["mass_kg"], *report["atoms_mol"].values()):
        for basis in ("per_box", "per_m3"):
            assert (
                abs(table[basis]["residual"]) < 1e-12 * table[basis]["initial"]
            )
    return row


def test_peroxy_boxes_smoke(release, tmp_path):
    """Check each branch in both catalogs at both volumes and O2 controls."""
    catalog, snapshots = release
    pins = reservoir._peroxy_pins()
    # R4, R6a and R6d, including all three named rates and a literal law.
    for key, labels in (
        ("mcm", (144, 112, 122)),
        ("mcm-full", (10004, 10005, 13058)),
    ):
        for label in labels:
            rid = snapshots[key]["id"] + f"/{label}"
            assert rid in pins
            for i in range(4):
                _check_peroxy(catalog, tmp_path / "peroxy.lock", (i, rid))


@pytest.mark.slow
def test_all_peroxy_boxes(release, tmp_path):
    """Replay every ID with alternating volume and oxygen ownership."""
    catalog, _ = release
    # Assign volume and ownership before dispatch, independent of completion.
    pins = reservoir._peroxy_pins()
    assert len(pins) == 2278
    run_sweep(_check_peroxy, catalog, tmp_path, enumerate(sorted(pins)))


def _check_peroxy(catalog, path, case):
    i, rid = case
    (row,) = catalog.selection([rid])["reactions"]
    _extent(
        catalog,
        rid,
        path,
        _molecular_rate(row, 285),
        3 if i % 2 else 0.25,
        i % 4 < 2,
    )


@pytest.mark.parametrize(
    "key,label,products,a,c",
    [
        ("mcm", 122, {"CH3COCH2O", "OH"}, 1.36e-13 * 0.15, 1250),
        ("mcm", 198, {"HYPERACET"}, 1.36e-13 * 0.85, 1250),
        ("mcm", 722, {"C89CO2", "NO2"}, 2.3e-12 * 1.74, 0),
        ("mcm", 725, {"C89CO3H"}, 5.2e-13 * 0.41, 980),
        ("mcm", 854, {"C89CO2", "OH"}, 5.2e-13 * 0.44, 980),
        ("mcm-full", 52, {"CH3O", "NO2"}, 1.2e-12, 0),
        ("mcm-full", 999, {"C66OOH"}, 2.91e-13 * 0.770, 1300),
        ("mcm-full", 4049, {"CISOPCO", "NO2"}, 2.3e-12, 0),
        ("mcm-full", 6540, {"CH2CLOOH"}, 3.2e-13 * 0.3, 820),
        ("mcm-full", 7563, {"NPHEN1O", "NO2"}, 2.3e-12, 0),
        ("mcm-full", 8050, {"CHOMOHCO3H"}, 5.2e-13 * 0.56, 980),
        ("mcm-full", 13847, {"COHM2CO3H"}, 5.2e-13 * 0.41, 980),
        ("mcm-full", 14956, {"CH3SO2", "NO2"}, 2.3e-12 * 1.74, 0),
    ],
)
def test_branch(release, tmp_path, key, label, products, a, c):
    """Use hand-transcribed branch coefficients and product identities."""
    catalog, snapshots = release
    rid = snapshots[key]["id"] + f"/{label}"
    path = tmp_path / "branch.lock"
    row = _extent(catalog, rid, path, a * math.exp(c / 285), 0.25, True)
    assert row["products"].keys() == products
    assert catalog.selection([rid])["reactions"] == [row]
    default = catalog.requirements([rid])["channels"][rid]
    assert set(default["blockers"]) == {"atom_residual", "native_conversion"}
    offline = ChemistryCatalog(tmp_path / "empty")
    selected = offline.requirements(lock_path=path)["channels"][rid]
    assert selected["raw_rate_model"] == default["raw_rate_model"]
    assert selected["native_reaction"]["rate"]["units"] == "m^3/mol/s"
    assert selected["source_atom_delta"] == {"O": -2}
    assert not selected["blockers"]


def test_unreviewed_branches(release):
    """Exclude rearranged, odd, fragmented, uptake and competing channels."""
    catalog, snapshots = release
    for key, labels in [
        ("mcm", [12, 18, 52, 111, 113, 450, 726, 839]),
        (
            "mcm-full",
            [
                12,
                18,
                53,
                1000,
                5850,
                6892,
                7750,
                7761,
                8297,
                8567,
                8570,
                8757,
                9083,
                9220,
                9223,
                9289,
                9374,
                9376,
                9489,
                9883,
                9895,
                10237,
                10249,
                10271,
                10585,
                10597,
                10631,
                11206,
                11208,
                11747,
                11857,
                12249,
                12624,
                12658,
                13174,
                13189,
                13222,
                13323,
                13832,
                14131,
                14461,
                14466,
                14468,
                14548,
                14552,
                14557,
                14559,
                14916,
                14941,
                14951,
                14963,
                14965,
                16284,
                16285,
                16286,
                *range(16318, 16326),
            ],
        ),
    ]:
        for label in labels:
            rid = snapshots[key]["id"] + f"/{label}"
            assert "reservoir_option" not in catalog.show(rid)
            with pytest.raises(ValueError, match="no reviewed reservoir"):
                catalog.selection([rid], reservoir="O2")


def test_peroxy_selection(release, tmp_path):
    """Reject overlapping inventories, policy combinations and alias edits."""
    catalog, snapshots = release
    rid = snapshots["mcm"]["id"] + "/122"
    pair = [rid, snapshots["mcm-full"]["id"] + "/3780"]
    assert any(
        c["kind"] == "overlap" for c in catalog.requirements(pair)["conflicts"]
    )
    with pytest.raises(ValueError, match="isolated"):
        catalog.selection(pair, reservoir="O2")
    with pytest.raises(ValueError, match="close-oxygen"):
        catalog.selection([rid], reservoir="O2", close_oxygen=True)
    path = tmp_path / "peroxy.lock"
    catalog.export([rid], path, target="lock", reservoir="O2")
    original = path.read_text()
    inputs = _inputs(json.loads(original)["reactions"][0])
    box = bind_closed_box(lock_path=path, inputs=inputs)
    with pytest.raises(IncompatibleBoxInputError, match="duplicate"):
        GasChemistry(box.bound, prescribed=["O2", "O2"])
    with pytest.raises(MissingBoxInputError, match="gas:O2"):
        bind_closed_box(
            lock_path=path, inputs=inputs | {"columns": inputs["columns"][:-1]}
        )
    for field in (
        "files",
        "RO2",
        "expression",
        "rate_definitions",
        "kinetics",
        "rate_model",
        "evidence",
        "products",
        "stoichiometry",
    ):
        lock = json.loads(original)
        row = lock["reactions"][0]
        if field in ("files", "RO2"):
            lock["snapshots"][row["snapshot"]][field].pop()
        elif field == "products":
            row[field]["HO"] = row[field].pop("OH")
        elif field == "rate_definitions":
            row["metadata"][field] = {"KAPHO2": "1E-9"}
        elif field in lock["reservoir"]:
            lock["reservoir"][field] = 2
        else:
            del row[field]
        del lock["sha256"]
        lock["sha256"] = store._fingerprint(lock)
        path.write_text(json.dumps(lock))
        with pytest.raises(IncompatibleBoxInputError, match="reservoir"):
            bind_closed_box(lock_path=path, inputs=inputs)


def test_shared_structures(release):
    """Keep same-structure names separate even within a single snapshot."""
    catalog, snapshots = release
    ids = [snapshots["mcm-full"]["id"] + f"/{n}" for n in (8050, 13847)]
    first, second = [
        catalog.selection([rid], reservoir="O2")["reactions"][0] for rid in ids
    ]
    assert first["reactants"] == {"CHOMOHCO3": 1, "HO2": 1}
    assert second["reactants"] == {"COHM2CO3": 1, "HO2": 1}
    with pytest.raises(ValueError, match="isolated"):
        catalog.selection(ids, reservoir="O2")


@pytest.mark.parametrize(
    "name,loader",
    [
        ("peroxy", reservoir._peroxy_pins),
        ("products", reservoir._product_pins),
        ("uptake", reservoir._uptake_pins),
    ],
)
def test_peroxy_resource(monkeypatch, tmp_path, name, loader):
    """A damaged or substituted registry must not authorize an ID."""
    (tmp_path / f"mcm_{name}.tsv").write_text("mcm\t18\tR4-alkyl\tbogus\n")
    monkeypatch.setattr(reservoir, "files", lambda _: tmp_path)
    with pytest.raises(ValueError, match="inventory"):
        loader.__wrapped__()


# Literal A and C in A exp(C/T), independent of compiled catalog kinetics.
_INORGANIC = {
    4: ("NO2 + O = NO", 5.5e-12, 188),
    8: ("NO2 + O3 = NO3", 1.4e-13, -2470),
    11: ("NO2 + NO3 = NO + NO2", 4.50e-14, -1260),
    27: ("HO2 + NO3 = NO2 + OH", 4.0e-12, 0),
}
_COMPLETE = {
    **_INORGANIC,
    9188: ("HO2 + TM135O = TM135BZOL", 1e-13, 0),
    11702: ("DMEPH1O + HO2 = DMEPHOH", 1e-13, 0),
    11898: ("DEMPHSMS1O + HO2 = DEMPHOH", 1e-13, 0),
    14942: ("CH3SOO = CH3S", 3.50e10, -3560),
    14944: ("CH3S + O3 = CH3SO", 1.15e-12, 430),
    14952: ("CH3SOO2 = CH3SO", 9.10e10, -3560),
    14964: ("CH3SO2 + O3 = CH3SO3", 3.00e-13, 0),
    14966: ("CH3SO2O2 = CH3SO2", 3.01e10, -3560),
    14980: ("CH3SO3 + HO2 = MSA", 5.00e-11, 0),
    16326: ("ISOPBO2 = CISOPA", 8.62e15, -11322),
    16327: ("ISOPBO2 = TISOPA", 8.55e15, -10743),
    16328: ("ISOPAO2 = TISOPA", 2.86e14, -9028),
    16329: ("CISOPAO2 = CISOPA", 5.22e15, -9838),
    16330: ("ISOPDO2 = CISOPC", 1.05e16, -11705),
    16331: ("ISOPDO2 = TISOPC", 1.05e16, -11569),
    16332: ("ISOPCO2 = TISOPC", 2.13e14, -9984),
    16333: ("CISOPCO2 = CISOPC", 3.06e15, -10254),
}
_PHENOXY_OZONE = {
    7557: ("C6H5O", "C6H5O2"),
    7561: ("NPHEN1O", "NPHEN1O2"),
    7573: ("CATEC1O", "CATEC1O2"),
    7841: ("TOL1O", "OXYL1O2"),
    7847: ("MCATEC1O", "MCATEC1O2"),
    7857: ("NCRES1O", "NCRES1O2"),
    8163: ("MXY1O", "MXY1O2"),
    8175: ("MXCATEC1O", "MXCATEC1O2"),
    8201: ("NMXYOL1O", "NMXYOL1O2"),
    8577: ("PXY1O", "PXY1O2"),
    8589: ("PXCATEC1O", "PXCATEC1O2"),
    8615: ("NPXYOL1O", "NPXYOL1O2"),
    8925: ("OXY1O", "DM123O2"),
    8931: ("OXCATEC1O", "OXCATEC1O2"),
    8957: ("NOXYOL1O", "NOXYOL1O2"),
    9386: ("T124CAT1O", "T124CAT1O2"),
    9412: ("NT124L1O", "NT124L1O2"),
    9645: ("TM123O", "TM123O2"),
    9656: ("T123CAT1O", "T123CAT1O2"),
    9682: ("NT123L1O", "NT123L1O2"),
    10002: ("EBENZO", "EBENZO2"),
    10014: ("ECATEC1O", "ECATEC1O2"),
    10026: ("NEBNZ1O", "NEBNZ1O2"),
    10369: ("PBENZO", "PBENZO2"),
    10381: ("PCATEC1O", "PCATEC1O2"),
    10391: ("NPBNZ1O", "NPBNZ1O2"),
    10727: ("IPBENZO", "IPBENZO2"),
    10739: ("IPCATEC1O", "IPCATEC1O2"),
    10749: ("NIPBNZ1O", "NIPBNZ1O2"),
    10996: ("OET1O", "OET1O2"),
    11008: ("OTCATEC1O", "OTCATEC1O2"),
    11034: ("NOETOL1O", "NOETOL1O2"),
    11218: ("MTCATEC1O", "MTCATEC1O2"),
    11244: ("NMETOL1O", "NMETOL1O2"),
    11419: ("PET1O", "PET1O2"),
    11431: ("PTCATEC1O", "PTCATEC1O2"),
    11457: ("NPETOL1O", "NPETOL1O2"),
}


def _oxygen_history(duration):
    return dict(
        format="particula.gas-targets/1",
        units="mol/m^3",
        times_s=[0, duration / 2, duration],
        targets={
            "O2": dict(
                source="model",
                provenance="Synthetic",
                values=[0, 2e-8, 1e-8],
                qc=[0, 0, 0],
                interpolation="linear",
                max_gap_s=duration,
            )
        },
    )


@pytest.mark.parametrize(
    "extended", [False, pytest.param(True, marks=pytest.mark.slow)]
)
def test_oxygen_products(release, tmp_path, extended):
    """Check molecular laws, net stoichiometry and O2 ownership for every ID."""
    catalog, snapshots = release
    cases = []
    pins = reservoir._product_pins().copy()
    assert len(pins) == 62 and pins.keys().isdisjoint(reservoir._peroxy_pins())
    for key, laws in [("mcm", _INORGANIC), ("mcm-full", _COMPLETE)]:
        labels = set(laws)
        if key == "mcm-full":
            labels.update(_PHENOXY_OZONE)
        for label in sorted(labels):
            rid = snapshots[key]["id"] + f"/{label}"
            pins.pop(rid)
            cases.append((rid, key, label, extended))
    assert not pins
    run_sweep(_check_product_lock, catalog, tmp_path, cases)


def _check_product_lock(catalog, path, case):
    rid, key, label, extended = case
    laws = _INORGANIC if key == "mcm" else _COMPLETE
    catalog.export([rid], path, target="lock", reservoir="O2")
    lock = json.loads(path.read_text())
    (row,) = lock["reactions"]
    assert lock["reactions"] == catalog.selection([rid])["reactions"]
    term = lock["reservoir"]
    assert term["stoichiometry"] == 1 and term["kinetic_order"] == 0
    if label in _PHENOXY_OZONE:
        radical, product = _PHENOXY_OZONE[label]
        assert row["reactants"] == {radical: 1, "O3": 1}
        assert row["products"] == {product: 1}
        assert "phenoxy" in term["evidence"][1]
        a, c = 2.86e-13, 0
    else:
        equation, a, c = laws[label]
        assert row["equation"] == equation
    first_order = len(row["reactants"]) == 1
    assert row["kinetics"] == [a, c, 0, 300]
    selected = catalog.requirements(lock_path=path)["channels"][rid]
    assert selected["source_atom_delta"] == {"O": -2}
    assert selected["native_reaction"]["rate"]["units"] == (
        "1/s" if first_order else "m^3/mol/s"
    )
    # Compare at 0.3 lifetimes even for rapid S-O2 dissociation.
    k = a * math.exp(c / 285)
    duration = 0.3 / (k if first_order else k * 6.02214076e17 * 1e-8)
    inputs = _inputs(row) | {"duration_s": duration}
    # NO2 is returned in 11, so only NO3 decays.
    extent = 1e-8 * (
        -math.expm1(-0.3) if first_order or label == 11 else 0.3 / 1.3
    )
    _check_product(path, inputs, row, extent, extended)


def _check_product(path, inputs, row, extent, extended):
    for volume in (0.25, 3):
        for controls in (
            {},
            {"prescribed": ["O2"]},
            {"forcing": _oxygen_history(inputs["duration_s"])},
        ):
            # The slow parameter adds the other five cases for each ID.
            if extended == (volume == 0.25 and not controls):
                continue
            report = budget_report(
                lock_path=path,
                inputs=inputs,
                volume_m3=volume,
                solver=ChemistrySolver(
                    rtol=1e-10,
                    atol=1e-22,
                    max_step=max(1, inputs["duration_s"]),
                ),
                **controls,
            )
            event = report["channels"][row["id"]]
            assert event["orders"] == {"gas:" + n: 1 for n in row["reactants"]}
            assert event["extent_mol_m3"] == pytest.approx(
                extent, rel=2e-8, abs=0
            )
            for name, item in report["species"].items():
                delta = (
                    (name == "O2")
                    + row["products"].get(name, 0)
                    - row["reactants"].get(name, 0)
                )
                assert item["chemistry"]["mol"] == pytest.approx(
                    delta * extent * volume, rel=2e-8, abs=0
                )
            oxygen = report["species"]["O2"]
            assert oxygen["replacement"]["mol"] == pytest.approx(
                -extent * volume if controls else 0, rel=2e-8, abs=0
            )
            assert oxygen["target_change"]["mol"] == pytest.approx(
                1e-8 * volume if "forcing" in controls else 0, rel=1e-12, abs=0
            )
            for table in (report["mass_kg"], *report["atoms_mol"].values()):
                for basis in ("per_box", "per_m3"):
                    assert (
                        abs(table[basis]["residual"])
                        < 1e-12 * table[basis]["initial"]
                    )


def test_product_isolation(release, tmp_path):
    """Reject overlap, two O2 owners and tampering even after rechecksumming."""
    catalog, snapshots = release
    pair = [snapshots[key]["id"] + "/11" for key in ("mcm", "mcm-full")]
    assert any(
        c["kind"] == "overlap" for c in catalog.requirements(pair)["conflicts"]
    )
    with pytest.raises(ValueError, match="isolated"):
        catalog.selection(pair, reservoir="O2")
    path = tmp_path / "source.lock"
    catalog.export(pair[:1], path, target="lock", reservoir="O2")
    original = path.read_text()
    inputs = _inputs(json.loads(original)["reactions"][0])
    box = bind_closed_box(lock_path=path, inputs=inputs)
    with pytest.raises(IncompatibleBoxInputError, match="duplicate reservoir"):
        GasChemistry(box.bound, prescribed=["O2"], forcing=_oxygen_history(1))
    for field in (
        "files",
        "products",
        "expression",
        "evidence",
        "kinetic_order",
    ):
        lock = json.loads(original)
        row = lock["reactions"][0]
        if field == "files":
            lock["snapshots"][row["snapshot"]]["files"].pop()
        elif field == "products":
            del row[field]["NO2"]
        elif field == "expression":
            row[field] += "*1.0"
        else:
            lock["reservoir"][field] = 1
        del lock["sha256"]
        lock["sha256"] = store._fingerprint(lock)
        path.write_text(json.dumps(lock))
        with pytest.raises(IncompatibleBoxInputError, match="reservoir"):
            bind_closed_box(lock_path=path, inputs=inputs)
