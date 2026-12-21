"""Check both released SOAP schemes against isolated Fortran and hand sums."""

import json
from copy import deepcopy
from math import exp, fsum, nextafter
from pathlib import Path

import numpy as np
import pytest
from particula.dynamics.chemistry.catalog import ChemistryCatalog, soap
from particula.dynamics.chemistry.catalog.store import _fingerprint
from scripts.assess_chemical_catalog import assess_soap

BASE = "pmcamx-soap"
ALT = "pmcamx-soap-alt"
DATA = Path(__file__).resolve().parents[2] / "chemistry_catalog"


@pytest.fixture(scope="module")
def locks():
    """Use the committed snapshots, with no network or user database."""
    return {s: soap.soap_selection(DATA, s) for s in (BASE, ALT)}


@pytest.fixture
def frame():
    """Synthetic subroutine arguments, including explicit zero reservoirs."""
    return dict(
        temperature=298.0,
        pressure=1013.0,
        duration=1,
        units=dict(
            temperature="K",
            pressure="mb",
            duration="h",
            mixing_ratio="ppm",
            flux="ppm/h",
        ),
        gas=dict(dict.fromkeys(soap.GASES, 0), PAR=1),
        oxidants=dict(O=0, OH=1e-7, O3=0, NO3=0),
        bins=dict(dict.fromkeys(soap.BINS, 0), CNSB2=1),
        fluxes=dict.fromkeys(soap.FLUXES, 1),
    )


def _channel(result, group, label):
    (row,) = [v for k, v in result[group].items() if k.endswith("/" + label)]
    return row


@pytest.mark.parametrize(
    ("scheme", "gain", "expected"),
    [
        (BASE, 1.075, 0.3208870590),
        (ALT, 1.0, 0.2984995842),
    ],
)
def test_isolated_host(locks, frame, scheme, gain, expected):
    """REAL*4 SOACHEM with LADCO type-1 EXPTBL and KTHERM at 298 K."""
    before = deepcopy(frame)
    result = soap.diagnose_soap(locks[scheme], scheme=scheme, **frame)
    assert frame == before
    assert result["high_fraction"] == 0.3
    par = _channel(result, "precursors", "SOAP1")
    assert par["k_per_ppm_h"] == pytest.approx(
        8.1e-13 * 2.608e14 * 101300 / 298
    )
    assert par["raw_ppm_per_ppm"]["CAS3"] == pytest.approx(0.00391)
    assert par["scratch_loss_ppm"] == pytest.approx(1 - 0.9928447008, rel=1e-7)
    assert par["gain_ppm"]["CAS3"] == pytest.approx(
        1.4 * 0.00391 * par["scratch_loss_ppm"]
    )
    bins = result["bins_ppm"]
    assert bins["CAS2"]["final"] == pytest.approx(
        3.571365596e-6, rel=2e-7, abs=0
    )
    assert bins["CAS3"]["final"] == pytest.approx(
        3.584590741e-5, rel=2e-7, abs=0
    )
    assert bins["CAS1"]["final"] == 0
    aging = _channel(result, "aging", "aging-20-19")
    assert aging["factor"] == gain
    assert aging["k_per_ppm_h"] == pytest.approx(3545337.5, rel=1e-7)
    assert bins["CNSB1"]["final"] == pytest.approx(expected, rel=1e-7)
    assert bins["CNSB2"]["final"] == pytest.approx(0.7015004158, rel=1e-7)


@pytest.mark.parametrize("n", [54, 55, 56, 57, 58, 59, 60, 68, 69, 70])
def test_endpoints_and_competition(locks, frame, n):
    """All ten flux positions, including self-reactions with unit weight."""
    frame["fluxes"] = {i: int(i == n) for i in soap.FLUXES}
    frame["gas"]["ISOP"] = 0.1
    frame["oxidants"].update(O=1e-9, O3=0.04, NO3=1e-5)
    result = soap.diagnose_soap(locks[BASE], scheme=BASE, **frame)
    par = _channel(result, "precursors", "SOAP1")
    expected = 0.0023 if n in (54, 55, 68) else 0.0046
    assert par["raw_ppm_per_ppm"]["CAS3"] == expected
    rates = [
        3.6e-11 * 1e-9,
        2.54e-11 * exp(407.6 / 298) * 1e-7,
        7.86e-15 * exp(-1912 / 298) * 0.04,
        3.03e-12 * exp(-448 / 298) * 1e-5,
    ]
    loss = 0.1 * (1 - exp(-sum(rates) * 2.608e14 * 101300 / 298))
    for i, rate in enumerate(rates, 13):
        row = _channel(result, "precursors", f"SOAP{i}")
        assert row["scratch_loss_ppm"] == pytest.approx(
            loss * rate / sum(rates), rel=2e-6, abs=0
        )
        if i in (13, 16):
            assert list(row["gain_ppm"].values()) == [0] * 4


def test_inventory_and_denials(locks, tmp_path):
    """Resolve every ID independently while preserving native rejection."""
    results = assess_soap()
    for key in (BASE, ALT):
        data = results[key]
        rows = data["catalog"]["channels"]
        result = data["diagnostic"]
        assert len(result["precursors"]) == 23
        assert len(result["aging"]) == 48
        assert (
            rows.keys() == result["precursors"].keys() | result["aging"].keys()
        )
        assert all(
            r["blockers"] and r["next"] and r["native_reaction"] is None
            for r in rows.values()
        )
        assert {
            row["origin"]
            for row in result["aging"].values()
            if not row["enabled"]
        } == {"CBS2", "CBS3", "CBS4", "CBS5"}
        assert sum(v["factor"] == 1 for v in result["aging"].values()) == (
            0 if key == BASE else 20
        )
        for n in (21, 22, 23):
            row = _channel(result, "precursors", f"SOAP{n}")
            assert row["slot"] == "SQT" and row["provider"] == "TERP"
            assert row["parallel_cb05"] is None and row["scratch_loss_ppm"] > 0
        bins = result["bins_ppm"]
        assert len(bins) == 58
        for b in bins.values():
            assert b["final"] == pytest.approx(
                fsum(
                    [
                        b["initial"],
                        b["production"],
                        b["aging_gain"],
                        -b["aging_loss"],
                    ]
                ),
                rel=2e-15,
            )
        assert {name for name, b in bins.items() if b["unpaired_loss"]} == {
            "COO1",
            "COOB1",
        }
        assert {b["cg"] for b in bins.values() if not b["aging_loss"]} == {
            1,
            6,
            7,
            8,
            9,
            10,
            11,
            19,
            27,
            34,
            43,
            50,
        }
        assert fsum(
            b["final"] - b["initial"] for b in bins.values()
        ) == pytest.approx(
            result["external_production_ppm"]
            + result["aging_excess_ppm"]
            - result["unpaired_loss_ppm"],
            rel=1e-14,
        )
        path = tmp_path / "lock.json"
        path.write_text(json.dumps(locks[key]))
        with pytest.raises(ValueError, match="SOAP"):
            ChemistryCatalog(tmp_path / "db").export(
                [], tmp_path / "native.json", lock_path=path
            )
        assert not (tmp_path / "native.json").exists()


@pytest.mark.parametrize(
    ("field", "edge", "inside"),
    [
        ("temperature", 100.0, 298.0),
        ("temperature", 340.0, 298.0),
        ("pressure", 50.0, 1013.0),
        ("pressure", 1100.0, 1013.0),
    ],
)
def test_host_lookup_edges(locks, frame, field, edge, inside):
    """The first double inside the edge still hits the host's strict bound."""
    frame[field] = nextafter(edge, inside)
    with pytest.raises(ValueError, match="LADCO"):
        soap.diagnose_soap(locks[BASE], scheme=BASE, **frame)
    frame[field] = float(np.nextafter(np.float32(edge), np.float32(inside)))
    result = soap.diagnose_soap(locks[BASE], scheme=BASE, **frame)
    assert result["high_fraction"] == 0.3


def test_host_flux_overflow(locks, frame):
    """Rounded increments overflow in source order despite a finite sum."""
    step = 2.0**104
    rates = frame["fluxes"] = dict.fromkeys(reversed(soap.FLUXES), 0)
    rates[54] = 2.0**128 - 4 * step
    for i in (55, 68, 56, 58):
        rates[i] = 0.51 * step
    assert fsum(rates.values()) < float(np.finfo(np.float32).max)
    with pytest.raises(ValueError, match="branching"):
        soap.diagnose_soap(locks[BASE], scheme=BASE, **frame)
    # Three increments reach the largest finite float32. Keep double B.
    rates[58] = 0
    result = soap.diagnose_soap(locks[BASE], scheme=BASE, **frame)
    assert result["high_fraction"] == fsum(
        rates[i] for i in (54, 55, 68)
    ) / fsum(rates.values())


def test_host_flux_underflow(locks, frame):
    """A normal double sum can become subnormal after input rounding."""
    step = 2.0**-149
    rates = frame["fluxes"] = dict.fromkeys(soap.FLUXES, 0)
    rates[54] = 2.0**-126 - step
    for i in (55, 68, 56):
        rates[i] = 0.375 * step
    assert fsum(rates.values()) > 2.0**-126
    with pytest.raises(ValueError, match="branching"):
        soap.diagnose_soap(locks[BASE], scheme=BASE, **frame)
    rates[54] = 2.0**-126
    result = soap.diagnose_soap(locks[BASE], scheme=BASE, **frame)
    assert 0 < result["high_fraction"] < 1


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_host_array_scalar(locks, frame, dtype):
    """Convert a single host cell to a Python scalar before diagnosis."""
    oh_ppm = np.array([1e-7], dtype=dtype)
    frame["oxidants"]["OH"] = oh_ppm[0]
    with pytest.raises(ValueError, match="Python int or float"):
        soap.diagnose_soap(locks[BASE], scheme=BASE, **frame)
    frame["oxidants"]["OH"] = float(oh_ppm[0])
    result = soap.diagnose_soap(locks[BASE], scheme=BASE, **frame)
    assert result["bins_ppm"]["CNSB1"]["final"] == pytest.approx(0.3208870590)


def test_zero_and_cutoff(locks, frame):
    """Distinguish zero OH, an empty bin and two source precision cutoffs."""
    frame["oxidants"]["OH"] = 0
    frame["bins"]["CNSB2"] = 0
    result = soap.diagnose_soap(locks[BASE], scheme=BASE, **frame)
    assert all(b["final"] == 0 for b in result["bins_ppm"].values())
    frame["bins"]["CNSB2"] = 1
    frame["gas"]["TERP"] = 1
    frame["oxidants"]["O3"] = 0.04
    result = soap.diagnose_soap(locks[BASE], scheme=BASE, **frame)
    assert result["external_production_ppm"] > 0
    assert result["bins_ppm"]["CNSB2"]["final"] == 1
    frame["oxidants"]["O3"] = 0
    frame["gas"]["TERP"] = 0
    for oh, par in [(1e-14, 1), (1e-7, 1e-11)]:
        frame["oxidants"]["OH"] = oh
        frame["gas"]["PAR"] = par
        assert (
            soap.diagnose_soap(locks[BASE], scheme=BASE, **frame)[
                "external_production_ppm"
            ]
            == 0
        )


def test_identity(locks, frame):
    """Reject mixed, swapped, modified or rehashed selections."""
    with pytest.raises(ValueError, match="matching"):
        soap.diagnose_soap(locks[ALT], scheme=BASE, **frame)
    for change in ("swap", "missing", "source", "expression"):
        lock = deepcopy(locks[BASE])
        if change == "swap":
            lock["reactions"][0] = locks[ALT]["reactions"][0]
        elif change == "missing":
            lock["reactions"].pop()
        elif change == "source":
            next(iter(lock["snapshots"].values()))["files"][0]["sha256"] = (
                "0" * 64
            )
        else:
            lock["reactions"][0]["expression"] = "unknown(1)"
        with pytest.raises(ValueError, match="matching"):
            soap.diagnose_soap(lock, scheme=BASE, **frame)
        del lock["sha256"]
        lock["sha256"] = _fingerprint(lock)
        with pytest.raises(ValueError, match="matching"):
            soap.diagnose_soap(lock, scheme=BASE, **frame)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("duration", -1),
        ("duration", True),
        ("pressure", 101300),
        ("temperature", 340),
        ("gas", {"SQT": 0}),
        ("bins", {}),
        ("oxidants", dict(O=0, OH=float("nan"), NO3=0, O3=0)),
        ("fluxes", {"NOx": 1.0}),
        ("fluxes", dict.fromkeys(soap.FLUXES, 0)),
        ("fluxes", dict.fromkeys(soap.FLUXES, -1)),
        *(
            ("units", {k: unit})
            for k, unit in zip(
                ("temperature", "duration", "pressure", "mixing_ratio", "flux"),
                ("C", "s", "Pa", "ppb", "ppm/s"),
                strict=True,
            )
        ),
    ],
)
def test_bad_inputs(locks, frame, field, value):
    """Never substitute units, zero-fill missing bins or default B."""
    if field == "units":
        frame[field].update(value)
    else:
        frame[field] = value
    with pytest.raises(ValueError):
        soap.diagnose_soap(locks[BASE], scheme=BASE, **frame)


@pytest.mark.parametrize("scheme", [BASE, ALT])
def test_two_origins_one_destination(locks, frame, scheme):
    """Sum both incoming legs, excluding a same-call aging cascade."""
    frame["bins"] = dict(dict.fromkeys(soap.BINS, 0), CPOB2=0.25, COOB2=0.75)
    frame["pressure"] = 506.5
    result = soap.diagnose_soap(locks[scheme], scheme=scheme, **frame)
    bins = result["bins_ppm"]
    fraction = 1 - exp(-0.5 * 3545337.5e-7)
    for name, amount in (("CPOB2", 0.25), ("COOB2", 0.75)):
        assert bins[name]["aging_loss"] == pytest.approx(
            amount * fraction, rel=3e-7
        )
    factor = 1.075 if scheme == BASE else 1.0
    assert bins["COOB1"]["final"] == pytest.approx(fraction * factor, rel=3e-7)
    assert bins["COOB1"]["unpaired_loss"] == 0


def test_catalog_file_change(tmp_path):
    """Reject a replaced scheme before using any of its numeric fields."""
    (tmp_path / "snapshots.json").write_bytes(
        (DATA / "snapshots.json").read_bytes()
    )
    (tmp_path / f"{ALT}.jsonl").write_bytes(
        (DATA / f"{BASE}.jsonl").read_bytes()
    )
    with pytest.raises(ValueError, match="inventory mismatch"):
        soap.soap_selection(tmp_path, ALT)
