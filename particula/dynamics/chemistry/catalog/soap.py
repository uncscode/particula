"""Diagnose one PMCAMx-SR SOAP gas call from a complete release selection.

Theodoritsi, Ciarelli and Pandis, https://doi.org/10.5281/zenodo.4071362,
SR-1.0 and SR-1.0a. The caller supplies the state *after* CB05 chemistry.
This is a source calculation with external inputs and open material budgets.
It does not implement a process, solve gas chemistry or partition an aerosol.
"""

import json
import re
from collections import defaultdict
from math import exp, fsum
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from particula.dynamics.chemistry.catalog.bundle import _install_snapshot
from particula.dynamics.chemistry.catalog.readers import NUMBER
from particula.dynamics.chemistry.catalog.store import (
    ChemistryCatalog,
    _fingerprint,
    _json,
)
from particula.dynamics.chemistry.mechanism import _unique

# Catalog 1.0.0, all 71 rows, default oxygen policy. Includes every source
# digest, importer, ID, expression, unit, coefficient and native denial.
_LOCKS = {
    "pmcamx-soap": (
        "4e73182625d42691f01ac0d7b2049bdb5a7c0b070b39df0720e4e6e752f271b0"
    ),
    "pmcamx-soap-alt": (
        "8f0062cf4c4adb634b50d9a23c3f136e7450a99efbce06d7d36709cc6511ca44"
    ),
}
# chemdriv.f:767–860. These are the gas names in SOACHEM order, distinct
# from the aerosol property table order in Inc/dynamic.inc:139–203.
GASES = ("PAR", "CRES", "TOL", "XYL", "OLE", "IOLE", "ISOP", "TERP")
OXIDANTS = ("O", "OH", "O3", "NO3")
FLUXES = (54, 55, 68, 56, 58, 57, 59, 60, 69, 70)
BINS = tuple(
    f"{family}{i}"
    for family in ("CAS", "CBS", "CNS", "CNSB", "CPO", "COO", "CPOB", "COOB")
    for i in range(1, 6 if family in {"CAS", "CBS"} else 9)
)
# CB05 parallel channels, ebirxn7.f:167–208. SOAP21–23 have no SQT link.
_GAS_ROWS = (
    115,
    134,
    131,
    141,
    *range(119, 123),
    *range(127, 131),
    *range(144, 148),
    *range(153, 157),
    None,
    None,
    None,
)
_DISABLED = {1, 6, 11, 19, 27, 34, 43, 50}
_UNITS = {
    "temperature": "K",
    "pressure": "mb",
    "duration": "h",
    "mixing_ratio": "ppm",
    "flux": "ppm/h",
}


def _verified(selection: dict, scheme: str) -> dict:
    # Normalize to detached JSON before using any values from the lock.
    if type(scheme) is not str or scheme not in _LOCKS:
        raise ValueError("select pmcamx-soap or pmcamx-soap-alt")
    lock = json.loads(_json(selection), object_pairs_hook=_unique)
    if (
        not isinstance(lock, dict)
        or lock.pop("sha256", None) != _LOCKS[scheme]
        or _fingerprint(lock) != _LOCKS[scheme]
    ):
        raise ValueError("expected the complete matching SOAP 1.0.0 selection")
    lock["sha256"] = _LOCKS[scheme]
    return lock


def soap_selection(directory: Path, scheme: str) -> dict:
    """Read one selection from a checkout or worked example ZIP offline.

    Args:
        directory: Folder containing snapshots.json and the scheme JSONL.
        scheme: Either pmcamx-soap or pmcamx-soap-alt.

    Returns:
        Same lock as ChemistryCatalog.selection([release_snapshot_id]).
        Uses a temporary index and leaves the user's catalog untouched.
    """
    if type(scheme) is not str or scheme not in _LOCKS:
        raise ValueError("select pmcamx-soap or pmcamx-soap-alt")
    snapshot = json.loads(
        (directory / "snapshots.json").read_bytes(), object_pairs_hook=_unique
    )[scheme]
    data = (directory / f"{scheme}.jsonl").read_bytes()
    with TemporaryDirectory() as work:
        catalog = ChemistryCatalog(Path(work) / "catalog.db")
        with catalog._db() as db:
            _install_snapshot(db, snapshot, data)
        return _verified(catalog.selection([snapshot["id"]]), scheme)


def _quantity(value, maximum):
    if type(value) not in (int, float) or not 0 <= value <= maximum:
        raise ValueError(
            f"expected a finite Python int or float in [0, {maximum}]"
        )
    return float(value)


def _inputs(values, names, maximum=1e6):
    if (
        not isinstance(values, dict)
        or set(values) != set(names)
        or any(type(key) is not type(names[0]) for key in values)
    ):
        raise ValueError(f"expected exactly {names}")
    return {key: _quantity(values[key], maximum) for key in names}


def _high_fraction(fluxes):
    """Guard the host denominator before calculating B in double precision."""
    bounds = np.finfo(np.float32)
    rates = _inputs(fluxes, FLUXES, float(bounds.max))
    total = fsum(rates.values())
    if not float(bounds.tiny) <= total <= float(bounds.max):
        raise ValueError("undefined SOAP branching ratio")

    # chemdriv.f:792–795. Round each input and addition in source order.
    host_total = np.float32(0)
    try:
        with np.errstate(over="raise"):
            for index in FLUXES:
                host_total += np.float32(rates[index])
    except FloatingPointError as exc:
        raise ValueError("undefined SOAP branching ratio") from exc
    if not bounds.tiny <= host_total <= bounds.max:
        raise ValueError("undefined SOAP branching ratio")
    return fsum(rates[i] for i in FLUXES[:3]) / total


def _aging_rates(temperature, pressure):
    # LADCO exptbl.f:53–90 and ktherm.f:53–71. Type 1, order 2 is
    # linear in pressure. Interpolate 1/T, starting one step above TEMPLO.
    step = (340 - 100) / 100
    lower = 100 + step * (1 + int((temperature - (100 + step)) / step))
    weight = (temperature - lower) / step
    inverse = (1 - weight) / lower + weight / (lower + step)
    factor = 3600 * 2.462e13 * 298 * inverse * (pressure / 1013)
    return {179: 1e-11 * factor, 174: 0.0, 158: 4e-11 * factor}


def _fraction(exposure):
    # SOACHEM subtracts a default-REAL exponential from one. Preserve
    # cancellation at weak exposures, even when the pool is large.
    return 1.0 - float(np.float32(exp(-exposure)))


def _production(rows, gas, oxidants, temperature, pressure, hours, branch):
    """Allocate a single scratch loss across competing channels per slot."""
    grouped = defaultdict(list)
    conversion = 2.608e14 * (100 * pressure / temperature)
    for index, cb05 in enumerate(_GAS_ROWS, 1):
        row = rows[f"SOAP{index}"]
        slot, oxidant = row["equation"].split(" ->")[0].split(" + ")
        # Only the canonical, hash-verified numeric fields can reach here.
        match = re.fullmatch(
            rf"({NUMBER}) \* exp\(-\(({NUMBER})\)/T\)", row["expression"]
        )
        if not match:
            raise ValueError("unexpected SOAP rate format")
        a, e = match.groups()
        k = float(a) * exp(-float(e) / temperature) * conversion
        grouped[slot].append((row, cb05, oxidant, k, k * oxidants[oxidant]))

    channels = {}
    production = dict.fromkeys(BINS, 0.0)
    for slot, reactions in grouped.items():
        # Both TERP and the separate ninth slot read the same returned TERP.
        provider = "TERP" if slot == "SQT" else slot
        total = fsum(r[-1] for r in reactions)
        reacted = gas[provider] * _fraction(total * hours)
        if reacted < 1e-12:
            reacted = 0.0
        for row, cb05, oxidant, k, rate in reactions:
            extent = reacted * (rate / total) if total else 0.0
            meta = row["metadata"]
            yields = {
                name: branch * high + (1 - branch) * low
                for name, low, high in zip(
                    meta["yield_bins"],
                    meta["low_nox_yields"],
                    meta["high_nox_yields"],
                    strict=True,
                )
            }
            gains = {
                name: value * 1.4 * extent for name, value in yields.items()
            }
            for name, gain in gains.items():
                production[name] += gain
            channels[row["id"]] = dict(
                slot=slot,
                provider=provider,
                oxidant=oxidant,
                parallel_cb05=cb05,
                k_per_ppm_h=k,
                rate_per_h=rate,
                scratch_loss_ppm=extent,
                raw_ppm_per_ppm=yields,
                gain_ppm=gains,
            )
    return channels, production


def _aging(rows, initial, production, rates, exposure):
    """Freeze losses after production and before applying any aging gain."""
    balances = {}
    for index, name in enumerate(BINS, 1):
        before = initial[name] + production[name]
        number = 179 if index <= 5 else 174 if index <= 10 else 158
        loss = (
            0.0
            if index in _DISABLED
            else before * _fraction(rates[number] * exposure)
        )
        balances[name] = dict(
            cg=index,
            initial=initial[name],
            production=production[name],
            aging_loss=loss,
            aging_gain=0.0,
            cb05_rate=number,
            unpaired_loss=loss if index in (35, 51) else 0.0,
        )
    channels = {}
    for row in rows.values():
        if row["metadata"].get("kind") != "aging":
            continue
        (source,) = row["reactants"]
        ((target, factor),) = row["products"].items()
        origin = BINS[int(source[2:]) - 1]
        destination = BINS[int(target[2:]) - 1]
        number = balances[origin]["cb05_rate"]
        loss = balances[origin]["aging_loss"]
        gain = loss * factor
        balances[destination]["aging_gain"] += gain
        channels[row["id"]] = dict(
            origin=origin,
            destination=destination,
            cb05_rate=number,
            k_per_ppm_h=rates[number],
            enabled=rates[number] > 0,
            factor=factor,
            loss_ppm=loss,
            gain_ppm=gain,
            excess_ppm=gain - loss,
        )
    for item in balances.values():
        item["final"] = (
            item["initial"]
            + item["production"]
            - item["aging_loss"]
            + item["aging_gain"]
        )
    return channels, balances


def diagnose_soap(
    selection: dict,
    *,
    scheme: str,
    temperature: float,
    pressure: float,
    duration: float,
    gas: dict[str, float],
    oxidants: dict[str, float],
    bins: dict[str, float],
    fluxes: dict[int, float],
    units: dict[str, str],
) -> dict:
    """Evaluate one conditional SOAP call, without advancing native state.

    Supply quantities as built-in Python float or int values. Convert host
    array scalars, for example ``oxidants["OH"] = float(oh_ppm[cell])``.
    Temperature and pressure must remain inside the lookup bounds after
    rounding to single precision.

    Args:
        selection: Full 1.0.0 release lock from selection or soap_selection.
        scheme: pmcamx-soap or pmcamx-soap-alt, checked against the lock.
        temperature: Cell temperature, 100 < T < 340 K (LADCO).
        pressure: Cell pressure, 50 < P < 1100 mb.
        duration: One prescribed chemistry exposure, 0 to 1 hour.
        gas: All GASES in ppm after the host gas solve.
        oxidants: All OXIDANTS in ppm at that same return, held fixed.
        bins: All 58 BINS in ppm at entry to SOAP, keyed by gas name.
            All mixing ratios are finite scalars in [0, 1e6] ppm.
        fluxes: FLUXES keyed by integer CB05 ID, last EBI rates in ppm/h.
            Require a positive normal sum in single precision, including
            input rounding and each addition in FLUXES order.
        units: Exact temperature, pressure, duration, mixing_ratio and flux
            units K, mb, h, ppm and ppm/h. Explicit synthetic zeros allowed.

    Returns:
        Detached per-ID precursor and aging terms and per-bin balances.
        The open terms in ppm are external production, aging excess and
        unpaired loss. No oxidant or precursor debit is written back.

    Raises:
        ValueError: For mismatched selections, invalid units, missing or
            extra columns, invalid scalar domains or undefined branching.
    """
    lock = _verified(selection, scheme)
    if not isinstance(units, dict) or units != _UNITS:
        raise ValueError(f"expected units {_UNITS}")
    t = _quantity(temperature, 340)
    p = _quantity(pressure, 1100)
    if not (100 < np.float32(t) < 340 and 50 < np.float32(p) < 1100):
        raise ValueError("outside LADCO lookup domain")
    hours = _quantity(duration, 1)
    gas = _inputs(gas, GASES)
    oxidants = _inputs(oxidants, OXIDANTS)
    bins = _inputs(bins, BINS)
    branch = _high_fraction(fluxes)
    rows = {row["label"]: row for row in lock["reactions"]}
    precursors, production = _production(
        rows, gas, oxidants, t, p, hours, branch
    )
    exposure = oxidants["OH"] * hours
    aging, balances = _aging(
        rows, bins, production, _aging_rates(t, p), exposure
    )
    return dict(
        scheme=scheme,
        selection_sha256=lock["sha256"],
        high_fraction=branch,
        oh_ppm_h=exposure,
        precursors=precursors,
        aging=aging,
        bins_ppm=balances,
        external_production_ppm=fsum(production.values()),
        aging_excess_ppm=fsum(r["excess_ppm"] for r in aging.values()),
        unpaired_loss_ppm=fsum(b["unpaired_loss"] for b in balances.values()),
    )
